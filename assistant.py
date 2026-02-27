#!/usr/bin/env python3
import queue
import tempfile
import wave
import subprocess
import re
import xml.etree.ElementTree as ET
import time
from datetime import datetime
from collections import deque
import requests
import numpy as np
import sounddevice as sd
import webrtcvad
import trafilatura
from faster_whisper import WhisperModel

# =========================
# CONFIG
# =========================

# Сетевые адреса сервисов
MODEL_NAME = "gpt-oss:20b"
OLLAMA_URL = "http://localhost:11434"
SEARXNG_URL = "http://localhost:8081/search"

# Пути / файлы
SEARCH_RESULTS = 6
HISTORY_PATH = "history.txt"
PIPER_BIN = "/home/user/piper/piper-tts.sh"
PIPER_MODEL = "/home/user/piper/ru_RU-irina-medium.onnx"
TTS_WAV_PATH = "/tmp/tts.wav"
BEEP_WAV_PATH = "/tmp/wake_beep.wav"

# Язык и параметры STT
LANGUAGE = "ru"
STT_DEVICE = "cuda"
STT_COMPUTE_TYPE = "float16"
WAKE_STT_MODEL = "base"
MAIN_STT_MODEL = "small"
STT_TEMPERATURE = 0.0
STT_USE_VAD_FILTER = True
STT_CONDITION_ON_PREVIOUS_TEXT = False
WAKE_STT_BEAM_SIZE = 2
MAIN_STT_BEAM_SIZE = 3

# Аудио поток
SAMPLERATE = 16000
BLOCK_MS = 30
BLOCKSIZE = int(SAMPLERATE * BLOCK_MS / 1000)

# VAD и тайминги распознавания
VAD_MODE = 2
WAKE_MAX_SILENCE_BLOCKS = 18      # 18*30ms = 540ms
CMD_MAX_SILENCE_BLOCKS = 70       # 70*30ms = 2100ms
FOLLOWUP_MAX_SILENCE_BLOCKS = 30  # 30*30ms = 900ms
FOLLOWUP_START_TIMEOUT_SEC = 3.0  # ждать начало доп. вопроса не дольше 3 сек
WAKE_POLL_START_TIMEOUT_SEC = 1.0 # шаг опроса wake-цикла
MIN_SPEECH_BLOCKS = 5
PRE_SPEECH_BLOCKS = 12            # 12*30ms = 360ms, меньше риска "срезать" начало

# Отсечки шума / коротких фрагментов
MIN_AUDIO_SECONDS = 0.7
MIN_RMS = 180                  # 150–600 подстрой

# Wake-фразы
WAKE_PHRASES = [
    "ассистент",
    "компьютер",
    "эй ассистент",
    "слушай ассистент",
]
WAKE_MIN_RMS = 160
WAKE_TIMEOUT_SEC = 12          # 0 = ждать бесконечно

# Генерация (обычный диалог)
MAX_TURNS = 12
MAX_RESPONSE_TOKENS = 512
CHAT_TEMPERATURE = 0.3
CHAT_TIMEOUT_SEC = 180

# Генерация (суммаризация поиска)
SEARCH_SUMMARY_TEMPERATURE = 0.2
SEARCH_SUMMARY_MAX_TOKENS = 600
SEARCH_SUMMARY_TIMEOUT_SEC = 120

# Поиск SearXNG
SEARXNG_LANGUAGE = "ru"
SEARXNG_SAFESEARCH = 1
SEARXNG_TIMEOUT_SEC = 20
SEARXNG_USER_AGENT = "voice-assistant/1.0 (+searxng-json-client)"
PAGE_FETCH_TIMEOUT_SEC = 12
PAGE_FETCH_MAX_CHARS = 300000
PAGE_TEXT_MAX_CHARS = 20000
SEARCH_MAX_PAGES_TO_READ = 4
SEARCH_SUMMARY_CONTEXT_MAX_CHARS = 124000
SEARCH_SUMMARY_MAX_PAGE_SOURCES = 4
SEARCH_SUMMARY_MAX_SNIPPET_SOURCES = 3
SEARCH_SUMMARY_TEXT_PER_SOURCE_MAX_CHARS = 10000

# Системные промпты модели
SYSTEM_PROMPT = (
    "Ты голосовой ассистент. Всегда отвечай по-русски. "
    "Кратко: 1–3 предложения. Если неясно — задай 1 вопрос. Не используй в ответах markdown, списки, эмодзи. Пиши только текст без всяких пояснений."
)
SEARCH_SUMMARY_SYSTEM_PROMPT = (
    "Ты делаешь сводку веб-поиска на русском.\n"
    "Правила:\n"
    "1) Основной источник — поля 'Текст страницы' где Тип источника = page.\n"
    "2) Если у источника Тип=snippet, используй его ТОЛЬКО если нет page-источников по теме.\n"
    "3) Не выдумывай фактов: если в тексте нет версии/даты/цифры — так и скажи.\n"
    "Формат ответа:\n"
    "A) Короткий ответ (3–6 предложений).\n"
)

# Тексты интерфейса/ответов (для быстрой подстройки)
WAKE_WAIT_TEXT = "🟡 Жду ключевую фразу (например: «ассистент») ..."
WAKE_MISSED_TEXT = "🟠 Wake-фраза не обнаружена, перехожу к приему команды."
COMMAND_PROMPT_TEXT = "🎤 Говорите команду..."
FOLLOWUP_PROMPT_TEXT = "🎤 Доп. вопрос (3 сек)..."
WAKE_ONLY_ANSWER = "Слушаю."
EMPTY_MODEL_ANSWER = "Не удалось получить ответ. Повторите запрос."
SEARCH_EMPTY_QUERY_TEXT = "После фразы 'найди в интернет' нужно добавить сам запрос."
SEARCH_NO_RESULTS_TEXT = "По запросу ничего не нашлось."
SEARCH_ERROR_TEXT = "Не удалось выполнить поиск через SearXNG."

# Звуковой сигнал после wake-word
BEEP_FREQ = 880
BEEP_DURATION_SEC = 0.12
BEEP_VOLUME = 0.25

messages = [{"role": "system", "content": SYSTEM_PROMPT}]

# Модели STT
wake_stt = WhisperModel(WAKE_STT_MODEL, device=STT_DEVICE, compute_type=STT_COMPUTE_TYPE)
main_stt = WhisperModel(MAIN_STT_MODEL, device=STT_DEVICE, compute_type=STT_COMPUTE_TYPE)

audio_q: "queue.Queue[bytes]" = queue.Queue()
vad = webrtcvad.Vad(VAD_MODE)

def log_history(kind: str, text: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with open(HISTORY_PATH, "a", encoding="utf-8") as f:
            f.write(f"[{ts}] {kind}: {text}\n")
    except Exception:
        pass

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

    text = stt(main_stt, audio, beam_size=MAIN_STT_BEAM_SIZE)
    return text if text else ""

# =========================
# STT / LLM / TTS
# =========================

def stt(model: WhisperModel, audio_bytes: bytes, language: str = LANGUAGE, beam_size: int = MAIN_STT_BEAM_SIZE) -> str:
    wav_path = wav_from_bytes(audio_bytes)
    segments, _ = model.transcribe(
        wav_path,
        language=language,
        task="transcribe",
        vad_filter=STT_USE_VAD_FILTER,
        condition_on_previous_text=STT_CONDITION_ON_PREVIOUS_TEXT,
        temperature=STT_TEMPERATURE,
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
            "options": {"temperature": CHAT_TEMPERATURE, "num_predict": MAX_RESPONSE_TOKENS},
        },
        timeout=CHAT_TIMEOUT_SEC,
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

def _clean_text(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()

def _fetch_page_text(url: str) -> str:
    r = requests.get(
        url,
        headers={"User-Agent": SEARXNG_USER_AGENT, "Accept": "text/html,application/xhtml+xml"},
        timeout=PAGE_FETCH_TIMEOUT_SEC,
    )
    r.raise_for_status()
    content_type = (r.headers.get("content-type") or "").lower()
    if "html" not in content_type and "text/" not in content_type:
        raise requests.RequestException(f"Неподдерживаемый content-type страницы: {content_type}")
    body = (r.text or "")[:PAGE_FETCH_MAX_CHARS]
    text = trafilatura.extract(
        body,
        url=url,
        output_format="txt",
        include_tables=True,
        include_comments=False,
        deduplicate=True,
    ) or ""
    text = _clean_text(text)
    if not text:
        raise requests.RequestException("Страница пустая после извлечения текста")
    return text[:PAGE_TEXT_MAX_CHARS]

def build_search_documents(results: list[dict], max_pages: int = SEARCH_MAX_PAGES_TO_READ) -> list[dict]:
    docs: list[dict] = []
    for item in results:
        if len(docs) >= max_pages:
            break
        title = _clean_text(item.get("title") or "")
        url = _clean_text(item.get("url") or "")
        snippet = _clean_text(item.get("content") or "")
        if not url:
            continue
        try:
            page_text = _fetch_page_text(url)
            source_kind = "page"
        except requests.RequestException:
            # Fallback: если страницу нельзя прочитать, оставляем сниппет как слабый источник.
            page_text = snippet
            source_kind = "snippet"
        if not page_text:
            continue
        docs.append(
            {
                "title": title,
                "url": url,
                "snippet": snippet,
                "text": page_text,
                "source_kind": source_kind,
            }
        )
    return docs

def search_searxng(query: str, max_results: int = SEARCH_RESULTS) -> list[dict]:
    base_params = {
        "q": query,
        "language": SEARXNG_LANGUAGE,
        "safesearch": SEARXNG_SAFESEARCH,
    }
    headers = {
        "Accept": "application/json",
        "User-Agent": SEARXNG_USER_AGENT,
    }
    last_exc: Exception | None = None

    for url in _searxng_candidate_urls():
        try:
            r = requests.get(
                url,
                params={**base_params, "format": "json"},
                headers=headers,
                timeout=SEARXNG_TIMEOUT_SEC,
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
                    timeout=SEARXNG_TIMEOUT_SEC,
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

def summarize_search_results(user_query: str, docs: list[dict]) -> str:
    if not docs:
        return SEARCH_NO_RESULTS_TEXT

    page_docs = [d for d in docs if (d.get("source_kind") or "").lower() == "page"]
    snippet_docs = [d for d in docs if (d.get("source_kind") or "").lower() != "page"]

    if page_docs:
        selected_docs = page_docs[:SEARCH_SUMMARY_MAX_PAGE_SOURCES]
        corpus_mode = "page"
    else:
        selected_docs = snippet_docs[:SEARCH_SUMMARY_MAX_SNIPPET_SOURCES]
        corpus_mode = "snippet-fallback"

    context_lines = []
    for idx, item in enumerate(selected_docs, start=1):
        title = _clean_text(item.get("title") or "")
        url = _clean_text(item.get("url") or "")
        snippet = _clean_text(item.get("snippet") or "")
        text = _clean_text(item.get("text") or "")[:SEARCH_SUMMARY_TEXT_PER_SOURCE_MAX_CHARS]
        source_kind = item.get("source_kind") or "unknown"
        context_lines.append(
            f"{idx}. Заголовок: {title}\n"
            f"URL: {url}\n"
            f"Тип источника: {source_kind}\n"
            f"Сниппет: {snippet}\n"
            f"Текст страницы: {text}"
        )
    context = (
        f"Режим корпуса: {corpus_mode}\n"
        f"Всего документов: {len(docs)}\n"
        f"Page-источников: {len(page_docs)}\n"
        f"Snippet-источников: {len(snippet_docs)}\n\n"
        f"{'\n\n'.join(context_lines)}"
    )[:SEARCH_SUMMARY_CONTEXT_MAX_CHARS]

    r = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "system",
                    "content": SEARCH_SUMMARY_SYSTEM_PROMPT,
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
            "options": {"temperature": SEARCH_SUMMARY_TEMPERATURE, "num_predict": SEARCH_SUMMARY_MAX_TOKENS},
        },
        timeout=SEARCH_SUMMARY_TIMEOUT_SEC,
    )
    r.raise_for_status()
    return r.json()["message"]["content"].strip()

def web_search_and_summarize(text: str) -> str | None:
    query = extract_internet_search_query(text)
    if query is None:
        return None
    if not query:
        return SEARCH_EMPTY_QUERY_TEXT
    try:
        results = search_searxng(query, SEARCH_RESULTS)
        log_history("SEARXNG_QUERY", query)
        if results:
            lines = []
            for idx, item in enumerate(results, start=1):
                title = (item.get("title") or "").strip()
                url = (item.get("url") or "").strip()
                snippet = (item.get("content") or "").strip().replace("\n", " ")
                lines.append(f"{idx}) {title} | {url} | {snippet}")
            log_history("SEARXNG_RESULTS", " || ".join(lines))
        else:
            log_history("SEARXNG_RESULTS", "Пусто")
        docs = build_search_documents(results, SEARCH_MAX_PAGES_TO_READ)
        if docs:
            doc_lines = []
            for idx, d in enumerate(docs, start=1):
                doc_lines.append(
                    f"{idx}) {d.get('source_kind')} | {d.get('url')} | len={len(d.get('text') or '')}"
                )
            log_history("SEARXNG_DOCS", " || ".join(doc_lines))
        else:
            log_history("SEARXNG_DOCS", "Пусто")
        return summarize_search_results(query, docs)
    except requests.RequestException as exc:
        log_history("SEARXNG_ERROR", str(exc))
        return (
            f"{SEARCH_ERROR_TEXT} "
            f"Детали: {exc}. Проверь сервис на localhost:8081."
        )

def speak(text: str):
    if not text or not text.strip():
        return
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

def wait_for_wake() -> bool:
    print(WAKE_WAIT_TEXT)
    deadline = None
    if WAKE_TIMEOUT_SEC and WAKE_TIMEOUT_SEC > 0:
        deadline = time.monotonic() + WAKE_TIMEOUT_SEC

    while True:
        # Короткий timeout, чтобы цикл мог проверять дедлайн и не "залипал".
        audio = record_until_silence(WAKE_MAX_SILENCE_BLOCKS, start_timeout_sec=WAKE_POLL_START_TIMEOUT_SEC)
        if deadline is not None and time.monotonic() >= deadline:
            print(WAKE_MISSED_TEXT)
            return False
        if not audio:
            continue
        if rms_int16(audio) < WAKE_MIN_RMS:
            continue

        txt = stt(wake_stt, audio, beam_size=WAKE_STT_BEAM_SIZE)
        if not txt:
            continue

        # отладка (можно выключить)
        # print(f"[wake-stt] {txt}")

        if contains_wake(txt):
            print("🟢 Wake!")
            return True

        # fallback: если быстрая модель промахнулась, проверяем более точной
        txt_fallback = stt(main_stt, audio, beam_size=MAIN_STT_BEAM_SIZE)
        if contains_wake(txt_fallback):
            print("🟢 Wake!")
            return True

# =========================
# MAIN
# =========================

def main():
    print("✅ Ассистент запущен. Ctrl+C для выхода.")
    while True:
        wake_detected = wait_for_wake()
        if wake_detected:
            beep()
        text = listen_user_text(COMMAND_PROMPT_TEXT)
        if not text:
            continue

        # Диалог продолжается без wake-word, пока пользователь задает доп. вопросы
        while True:
            # если человек сказал только wakeword и ничего больше
            if contains_wake(text) and len(text.split()) <= 2:
                answer = WAKE_ONLY_ANSWER
            else:
                print("Вы:", text)
                log_history("USER", text)
                answer = web_search_and_summarize(text)
                if answer is None:
                    answer = ask_ollama(text)
                if not answer or not answer.strip():
                    answer = EMPTY_MODEL_ANSWER

            print("ИИ:", answer)
            log_history("ASSISTANT", answer)
            speak(answer)

            beep()
            text = listen_user_text(
                FOLLOWUP_PROMPT_TEXT,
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
