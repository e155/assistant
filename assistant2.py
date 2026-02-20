#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import queue
import tempfile
import wave
import subprocess
import requests

import numpy as np
import sounddevice as sd
import webrtcvad
from faster_whisper import WhisperModel
from openwakeword.model import Model as WakeWordModel

# =========================
# CONFIG
# =========================

# Ollama
MODEL_NAME = "mistral:7b-instruct-q4_K_M"
OLLAMA_URL = "http://localhost:11434"

# Whisper (STT)
WHISPER_SIZE = "small"          # tiny / base / small / medium ...
WHISPER_DEVICE = "cuda"         # "cuda" or "cpu"
WHISPER_COMPUTE = "float16"     # for cuda: float16; for cpu: int8

# Language for STT
STT_LANGUAGE = "ru"

# Piper TTS
# IMPORTANT: use your wrapper that sets LD_LIBRARY_PATH, for example:
# /home/user/piper/piper-tts.sh
PIPER_BIN = "/home/user/piper/piper-tts.sh"
PIPER_MODEL = "/home/user/piper/ru_RU-irina-medium.onnx"
TTS_WAV_PATH = "/tmp/tts.wav"

# Audio
SAMPLERATE = 16000
BLOCK_MS = 30                   # 10/20/30 ms for webrtcvad (30ms OK)
BLOCKSIZE = int(SAMPLERATE * BLOCK_MS / 1000)

# VAD (end-of-utterance)
VAD_MODE = 3                    # 0..3 (3 = strict)
MAX_SILENCE_BLOCKS = 20         # 20 * 30ms = 600ms silence to stop
MIN_SPEECH_BLOCKS = 8           # require at least 8 speech blocks (~240ms)

# Anti-hallucination gates (silence/noise)
MIN_AUDIO_SECONDS = 1.5         # ignore very short clips
MIN_RMS = 250                   # raise to 350-500 if still false triggers

# Wake word (start-of-utterance gate)
# Note: openWakeWord bundled models are mostly English.
# Common ones: "hey_jarvis", "alexa", "hey_mycroft", etc.
WAKEWORD = "hey_jarvis"
WAKE_THRESHOLD = 0.65           # 0.5–0.85 (higher = fewer false triggers)
WAKE_BLOCK_MS = 80
WAKE_BLOCKSIZE = int(SAMPLERATE * WAKE_BLOCK_MS / 1000)

# Chat memory
MAX_TURNS = 12  # keep last N user+assistant turns

SYSTEM_PROMPT = (
    "Ты голосовой ассистент. Всегда отвечай по-русски. "
    "Отвечай кратко: 1–3 предложения, без списков, если не попросили. "
    "Если запрос неясен — задай один уточняющий вопрос."
)

# =========================
# INIT
# =========================

audio_q: "queue.Queue[bytes]" = queue.Queue()
vad = webrtcvad.Vad(VAD_MODE)

whisper = WhisperModel(
    WHISPER_SIZE,
    device=WHISPER_DEVICE,
    compute_type=WHISPER_COMPUTE,
)

ww = WakeWordModel()

messages = [{"role": "system", "content": SYSTEM_PROMPT}]


# =========================
# HELPERS
# =========================

def rms_int16(audio_bytes: bytes) -> float:
    if not audio_bytes:
        return 0.0
    x = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
    return float(np.sqrt(np.mean(x * x)))


def input_callback(indata, frames, time, status):
    # indata is raw int16 when using RawInputStream
    audio_q.put(bytes(indata))


def record_until_silence() -> bytes:
    """
    Records mono 16kHz int16 audio until silence is detected.
    Uses WebRTC VAD on 30ms frames.
    """
    voiced_frames = []
    silence_counter = 0
    speech_blocks = 0

    # Clear old queued audio (important after wake word / previous recordings)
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
                # unexpected size, skip
                continue

            if vad.is_speech(frame, SAMPLERATE):
                voiced_frames.append(frame)
                speech_blocks += 1
                silence_counter = 0
            else:
                # keep a tiny tail of non-speech can be useful, but optional
                silence_counter += 1
                if silence_counter > MAX_SILENCE_BLOCKS:
                    break

    if speech_blocks < MIN_SPEECH_BLOCKS:
        return b""

    return b"".join(voiced_frames)


def transcribe(audio_bytes: bytes) -> str:
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        wf = wave.open(f.name, "wb")
        wf.setnchannels(1)
        wf.setsampwidth(2)  # int16
        wf.setframerate(SAMPLERATE)
        wf.writeframes(audio_bytes)
        wf.close()

        segments, _info = whisper.transcribe(
            f.name,
            language=STT_LANGUAGE,
            task="transcribe",
            vad_filter=True,
            condition_on_previous_text=False,
            temperature=0.0,
            beam_size=1,
        )

        text = "".join(seg.text for seg in segments).strip()
        return text


def trim_chat_history():
    global messages
    # keep: system + last MAX_TURNS*2 messages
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
            "options": {
                "temperature": 0.3,
                "num_predict": 160,  # limit verbosity
            },
        },
        timeout=180,
    )
    r.raise_for_status()
    answer = r.json()["message"]["content"].strip()

    messages.append({"role": "assistant", "content": answer})
    trim_chat_history()
    return answer


def speak(text: str):
    """
    Uses Piper wrapper (piper-tts.sh) to synthesize to /tmp/tts.wav, then plays via aplay.
    """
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
