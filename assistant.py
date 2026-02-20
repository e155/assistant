import sounddevice as sd
import numpy as np
import queue
import webrtcvad
import requests
import subprocess
import tempfile
import wave
from faster_whisper import WhisperModel
from openwakeword.model import Model as WakeWordModel

MODEL_NAME = "gemma3:12b"
PIPER_MODEL = "/home/user/piper/ru_RU-irina-medium.onnx"  # поменяй user
PIPER_BIN = "/home/user/piper/piper-tts.sh"  # путь к обёртке piper


WAKEWORD = "hey_jarvis"   # можно поменять на другую доступную
WAKE_THRESHOLD = 0.6      # 0.4–0.8, чем выше — тем меньше ложных срабатываний

ww = WakeWordModel(wakeword_models=[WAKEWORD])

def wait_for_wake_word():
    print(f"🟡 Жду ключевую фразу: {WAKEWORD} ...")
    block_ms = 80
    block = int(samplerate * block_ms / 1000)

    with sd.InputStream(samplerate=samplerate, channels=1, dtype="float32", blocksize=block) as stream:
        while True:
            data, _ = stream.read(block)       # shape (block, 1)
            audio = data[:, 0]                 # shape (block,)

            scores = ww.predict(audio)         # dict: {wakeword: score}
            score = float(scores.get(WAKEWORD, 0.0))

            if score >= WAKE_THRESHOLD:
                print("🟢 Wake word!")
                ww.reset()  # сброс внутреннего состояния
                return


samplerate = 16000
block_duration = 30
vad = webrtcvad.Vad(2)
q = queue.Queue()

model = WhisperModel("small", device="cuda", compute_type="float16")


def callback(indata, frames, time, status):
    q.put(bytes(indata))

def record_until_silence():
    voiced_frames = []
    silence_counter = 0
    max_silence = 20

    with sd.RawInputStream(samplerate=samplerate,
                           blocksize=int(samplerate * block_duration / 1000),
                           dtype='int16',
                           channels=1,
                           callback=callback):

        while True:
            frame = q.get()
            if vad.is_speech(frame, samplerate):
                voiced_frames.append(frame)
                silence_counter = 0
            else:
                silence_counter += 1
                if silence_counter > max_silence:
                    break

    return b''.join(voiced_frames)

def transcribe(audio_bytes):
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        wf = wave.open(f.name, 'wb')
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(samplerate)
        wf.writeframes(audio_bytes)
        wf.close()

        segments, _ = model.transcribe(f.name, language="ru", task="transcribe")

        text = "".join([seg.text for seg in segments])
        return text.strip()

SYSTEM_PROMPT = (
    "Ты голосовой ассистент. "
    "Всегда отвечай по-русски.  Помни контекст текущего разговора."
    "Отвечай кратко, 1-3 предложения, без списков, если не попросили. "
    "Если запрос непонятен — задай 1 уточняющий вопрос."
)

messages = [{"role": "system", "content": SYSTEM_PROMPT}]
MAX_TURNS = 12  # сколько последних реплик хранить (память)

def ask_ollama(user_text: str) -> str:
    global messages

    messages.append({"role": "user", "content": user_text})

    r = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": MODEL_NAME,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.3, "num_predict": 160},
        },
        timeout=180,
    )
    r.raise_for_status()
    answer = r.json()["message"]["content"].strip()

    messages.append({"role": "assistant", "content": answer})

    # Обрезаем историю, чтобы не раздувалась
    # (оставляем system + последние MAX_TURNS*2 сообщений)
    if len(messages) > 1 + MAX_TURNS * 2:
        messages = [messages[0]] + messages[-MAX_TURNS * 2 :]

    return answer


def speak(text):
    subprocess.run(
        [PIPER_BIN, "--model", PIPER_MODEL, "--output_file", "/tmp/tts.wav"],
        input=text.encode("utf-8"),
        check=True,
    )
    subprocess.run(["aplay", "-D", "default", "/tmp/tts.wav"], check=False)

while True:
    print("🎤 Говорите...")
    audio = record_until_silence()
    text = transcribe(audio)
    print("Вы:", text)

    if not text:
        continue

    answer = ask_ollama(text)
    print("ИИ:", answer)

    speak(answer)
