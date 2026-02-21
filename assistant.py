#!/usr/bin/env python3
import queue
import tempfile
import wave
import subprocess
import re
import xml.etree.ElementTree as ET
from collections import deque
import requests
import numpy as np
import sounddevice as sd
import webrtcvad
from faster_whisper import WhisperModel

# =========================
# CONFIG
# =========================

MODEL_NAME = "gpt-oss:20b"
OLLAMA_URL = "http://localhost:11434"
SEARXNG_URL = "http://localhost:8081/search"
SEARCH_RESULTS = 6

# Piper wrapper (у тебя уже работает)
PIPER_BIN = "/home/user/piper/piper-tts.sh"
PIPER_MODEL = "/home/user/piper/ru_RU-irina-medium.onnx"
TTS_WAV_PATH = "/tmp/tts.wav"

SAMPLERATE = 16000
BLOCK_MS = 30
BLOCKSIZE = int(SAMPLERATE * BLOCK_MS / 1000)

# VAD
VAD_MODE = 2
WAKE_MAX_SILENCE_BLOCKS = 20      # 20*30ms = 600ms (быстрый отклик wake)
CMD_MAX_SILENCE_BLOCKS = 100      # 100*30ms = 3000ms (дольше ждать команду)
FOLLOWUP_MAX_SILENCE_BLOCKS = 35  # 35*30ms = 1050ms (быстрее завершать доп. вопрос)
FOLLOWUP_START_TIMEOUT_SEC = 3.0  # ждать начало доп. вопроса не дольше 3 сек
MIN_SPEECH_BLOCKS = 5
PRE_SPEECH_BLOCKS = 8             # 8*30ms = 240ms, чтобы не резать начало фраз

# Анти-галлюцинации
MIN_AUDIO_SECONDS = 0.6
MIN_RMS = 180                  # 150–600 подстрой

# "Wake word" на Whisper
WAKE_PHRASES = [
    "ассистент",
    "компьютер",
    "эй ассистент",
    "слушай ассистент",
]
WAKE_MIN_RMS = 160
WAKE_TIMEOUT_SEC = 0           # 0 = ждать бесконечно

# Звуковой сигнал после wake-word
BEEP_FREQ = 880
BEEP_DURATION_SEC = 0.12
BEEP_VOLUME = 0.25
BEEP_WAV_PATH = "/tmp/wake_beep.wav"

# Модели STT
wake_stt = WhisperModel("base", device="cuda", compute_type="float16")
main_stt = WhisperModel("small", device="cuda", compute_type="float16")

SYSTEM_PROMPT = (
    "Ты голосовой ассистент. Всегда отвечай по-русски. "
    "Кратко: 1–3 предложения. Если неясно — задай 1 вопрос. Не используй в ответах markdown, списки, эмодзи. Пиши только текст без всяких пояснений."
)

messages = [{"role": "system", "content": SYSTEM_PROMPT}]
MAX_TURNS = 12
MAX_RESPONSE_TOKENS = 512

audio_q: "queue.Queue[bytes]" = queue.Queue()
vad = webrtcvad.Vad(VAD_MODE)

# =========================
# AUDIO HELPERS
# =========================

def input_callback(indata, frames, time, status):
    audio_q.put(bytes(indata))

def rms_int16(audio_bytes: bytes) -> float:
    if not audio_bytes:
        return 0.0
    x = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
    return float(np.sqrt(np.mean(x * x)))

def record_until_silence(max_silence_blocks: int, start_timeout_sec: float | None = None) -> bytes:
    voiced_frames = []
    pre_roll = deque(maxlen=PRE_SPEECH_BLOCKS)
    silence_counter = 0
    speech_blocks = 0
    started = False
    blocks_seen = 0
    start_timeout_blocks = None
    if start_timeout_sec is not None and start_timeout_sec > 0:
        start_timeout_blocks = int(start_timeout_sec * 1000 / BLOCK_MS)

    # очистка очереди
    while not audio_q.empty():
        try:
            audio_q.get_nowait()
        except queue.Empty:
            break

    with sd.RawInputStream(
        samplerate=SAMPLERATE,
        blocksize=BLOCKSIZE,
        dtype="int16",
        channels=1,
        callback=input_callback,
    ):
        while True:
            frame = audio_q.get()
            if len(frame) != 2 * BLOCKSIZE:
                continue
            blocks_seen += 1

            is_speech = vad.is_speech(frame, SAMPLERATE)
            if not started:
                pre_roll.append(frame)
                if is_speech:
                    started = True
                    voiced_frames.extend(pre_roll)
                    speech_blocks += 1
                    silence_counter = 0
                elif start_timeout_blocks is not None and blocks_seen >= start_timeout_blocks:
                    break
            else:
                voiced_frames.append(frame)
                if is_speech:
                    speech_blocks += 1
                    silence_counter = 0
                else:
                    silence_counter += 1
                    if silence_counter > max_silence_blocks:
                        break

    if speech_blocks < MIN_SPEECH_BLOCKS:
        return b""
    return b"".join(voiced_frames)

def wav_from_bytes(audio_bytes: bytes) -> str:
    f = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    wf = wave.open(f.name, "wb")
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(SAMPLERATE)
    wf.writeframes(audio_bytes)
    wf.close()
    return f.name

def beep():
    n = int(SAMPLERATE * BEEP_DURATION_SEC)
    if n <= 0:
        return

    t = np.arange(n, dtype=np.float32) / SAMPLERATE
    tone = (BEEP_VOLUME * np.sin(2 * np.pi * BEEP_FREQ * t))
    pcm = np.clip(tone * 32767.0, -32768, 32767).astype(np.int16).tobytes()

    wf = wave.open(BEEP_WAV_PATH, "wb")
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(SAMPLERATE)
    wf.writeframes(pcm)
    wf.close()

    try:
        # aplay уже используется в speak(), обычно стабильнее здесь, чем sd.play/sd.wait
        subprocess.run(
            ["aplay", "-q", "-D", "default", BEEP_WAV_PATH],
            check=False,
            timeout=2,
        )
    except Exception:
        pass

def listen_user_text(
    prompt: str,
    max_silence_blocks: int = CMD_MAX_SILENCE_BLOCKS,
    start_timeout_sec: float | None = None,
) -> str:
    print(prompt)
    audio = record_until_silence(max_silence_blocks, start_timeout_sec=start_timeout_sec)
    if not audio:
        return ""

    min_bytes = int(SAMPLERATE * MIN_AUDIO_SECONDS) * 2
    if len(audio) < min_bytes:
        return ""

    if rms_int16(audio) < MIN_RMS:
        return ""

    text = stt(main_stt, audio, beam_size=1)
    return text if text else ""

# =========================
# STT / LLM / TTS
# =========================

def stt(model: WhisperModel, audio_bytes: bytes, language="ru", beam_size: int = 1) -> str:
    wav_path = wav_from_bytes(audio_bytes)
    segments, _ = model.transcribe(
        wav_path,
        language=language,
        task="transcribe",
        vad_filter=True,
        condition_on_previous_text=False,
        temperature=0.0,
        beam_size=beam_size,
    )
    text = "".join(seg.text for seg in segments).strip().lower()
    return text

def trim_chat_history():
    global messages
    limit = 1 + MAX_TURNS * 2
    if len(messages) > limit:
        messages = [messages[0]] + messages[-MAX_TURNS * 2:]

def ask_ollama(user_text: str) -> str:
    global messages
    messages.append({"role": "user", "content": user_text})
    trim_chat_history()
    r = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": MODEL_NAME,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.3, "num_predict": MAX_RESPONSE_TOKENS},
        },
        timeout=180,
    )
    r.raise_for_status()
    answer = r.json()["message"]["content"].strip()
    messages.append({"role": "assistant", "content": answer})
    trim_chat_history()
    return answer

def extract_internet_search_query(text: str) -> str | None:
    match = re.match(r"^\s*найди в интернет(?:е)?\s*(.*)$", text.lower())
    if not match:
        return None
    return match.group(1).strip()

def _searxng_candidate_urls() -> list[str]:
    base = SEARXNG_URL.rstrip("/")
    if base.endswith("/search"):
        return [base]
    return [f"{base}/search", base]

def _parse_searxng_json_response(resp: requests.Response) -> dict:
    # SearXNG иногда отвечает HTML (ошибка/редирект), даже если запрошен format=json.
    # В этом случае даем понятную диагностику вместо "Expecting value".
    content_type = (resp.headers.get("content-type") or "").lower()
    if "json" not in content_type:
        preview = (resp.text or "").strip().replace("\n", " ")[:180]
        raise requests.RequestException(
            f"Неверный content-type: {content_type or 'unknown'}, "
            f"status={resp.status_code}, body='{preview}'"
        )
    try:
        data = resp.json()
    except ValueError as exc:
        preview = (resp.text or "").strip().replace("\n", " ")[:180]
        raise requests.RequestException(
            f"Ответ не JSON: status={resp.status_code}, body='{preview}'"
        ) from exc
    if not isinstance(data, dict):
        raise requests.RequestException(
            f"Некорректный JSON-формат ответа: {type(data).__name__}"
        )
    return data

def _parse_searxng_rss_response(resp: requests.Response, max_results: int) -> list[dict]:
    body = (resp.text or "").strip()
    if not body:
        raise requests.RequestException("RSS-ответ пустой")
    try:
        root = ET.fromstring(body)
    except ET.ParseError as exc:
        preview = body.replace("\n", " ")[:180]
        raise requests.RequestException(
            f"Не удалось распарсить RSS: status={resp.status_code}, body='{preview}'"
        ) from exc

    items = root.findall(".//item")
    results: list[dict] = []
    for item in items[:max_results]:
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        desc = (item.findtext("description") or "").strip()
        if not (title or link or desc):
            continue
        results.append({"title": title, "url": link, "content": desc})
    return results

def search_searxng(query: str, max_results: int = SEARCH_RESULTS) -> list[dict]:
    base_params = {
        "q": query,
        "language": "ru",
        "safesearch": 1,
    }
    headers = {
        "Accept": "application/json",
        "User-Agent": "voice-assistant/1.0 (+searxng-json-client)",
    }
    last_exc: Exception | None = None

    for url in _searxng_candidate_urls():
        try:
            r = requests.get(
                url,
                params={**base_params, "format": "json"},
                headers=headers,
                timeout=20,
            )
            r.raise_for_status()
            payload = _parse_searxng_json_response(r)
            return payload.get("results", [])[:max_results]
        except requests.RequestException as exc:
            last_exc = exc
            try:
                r = requests.get(
                    url,
                    params={**base_params, "format": "rss"},
                    headers=headers,
                    timeout=20,
                )
                r.raise_for_status()
                results = _parse_searxng_rss_response(r, max_results)
                if results:
                    return results
            except requests.RequestException as rss_exc:
                last_exc = rss_exc
                continue

    if last_exc:
        raise last_exc
    raise requests.RequestException("SearXNG request failed without explicit error")

def summarize_search_results(user_query: str, results: list[dict]) -> str:
    if not results:
        return "По запросу ничего не нашлось."

    context_lines = []
    for idx, item in enumerate(results, start=1):
        title = (item.get("title") or "").strip()
        url = (item.get("url") or "").strip()
        snippet = (item.get("content") or "").strip()
        context_lines.append(
            f"{idx}. Заголовок: {title}\nURL: {url}\nФрагмент: {snippet}"
        )
    context = "\n\n".join(context_lines)

    r = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Ты делаешь краткую сводку результатов веб-поиска на русском. "
                        "Дай 2-4 предложения по сути. Не используй markdown и списки. "
                        "Если данные противоречивы или слабые, скажи об этом явно."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Запрос пользователя: {user_query}\n\n"
                        f"Результаты поиска:\n{context}"
                    ),
                },
            ],
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": 240},
        },
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["message"]["content"].strip()

def web_search_and_summarize(text: str) -> str | None:
    query = extract_internet_search_query(text)
    if query is None:
        return None
    if not query:
        return "После фразы 'найди в интернет' нужно добавить сам запрос."
    try:
        results = search_searxng(query, SEARCH_RESULTS)
        return summarize_search_results(query, results)
    except requests.RequestException as exc:
        return (
            "Не удалось выполнить поиск через SearXNG. "
            f"Детали: {exc}. Проверь сервис на localhost:8081."
        )

def speak(text: str):
    subprocess.run(
        [PIPER_BIN, "--model", PIPER_MODEL, "--output_file", TTS_WAV_PATH],
        input=text.encode("utf-8"),
        check=True,
    )
    player = subprocess.Popen(["aplay", "-D", "default", TTS_WAV_PATH])
    try:
        player.wait()
    except KeyboardInterrupt:
        try:
            player.terminate()
        except Exception:
            pass
        raise

# =========================
# WAKE LOOP
# =========================

def contains_wake(text: str) -> bool:
    # простая проверка: наличие любой ключевой фразы как подстроки
    t = text.lower()
    return any(p in t for p in WAKE_PHRASES)

def wait_for_wake():
    print("🟡 Жду ключевую фразу (например: «ассистент») ...")
    while True:
        audio = record_until_silence(WAKE_MAX_SILENCE_BLOCKS)
        if not audio:
            continue
        if rms_int16(audio) < WAKE_MIN_RMS:
            continue

        txt = stt(wake_stt, audio)
        if not txt:
            continue

        # отладка (можно выключить)
        # print(f"[wake-stt] {txt}")

        if contains_wake(txt):
            print("🟢 Wake!")
            return

        # fallback: если быстрая модель промахнулась, проверяем более точной
        txt_fallback = stt(main_stt, audio)
        if contains_wake(txt_fallback):
            print("🟢 Wake!")
            return

# =========================
# MAIN
# =========================

def main():
    print("✅ Ассистент запущен. Ctrl+C для выхода.")
    while True:
        wait_for_wake()
        beep()
        text = listen_user_text("🎤 Говорите команду...")
        if not text:
            continue

        # Диалог продолжается без wake-word, пока пользователь задает доп. вопросы
        while True:
            # если человек сказал только wakeword и ничего больше
            if contains_wake(text) and len(text.split()) <= 2:
                answer = "Слушаю."
            else:
                print("Вы:", text)
                answer = web_search_and_summarize(text)
                if answer is None:
                    answer = ask_ollama(text)

            print("ИИ:", answer)
            speak(answer)

            beep()
            text = listen_user_text(
                "🎤 Доп. вопрос (3 сек)...",
                max_silence_blocks=FOLLOWUP_MAX_SILENCE_BLOCKS,
                start_timeout_sec=FOLLOWUP_START_TIMEOUT_SEC,
            )
            if not text:
                break

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nВыход.")
