# Голосовой ассистент (`assistant3.py`)

Локальный русскоязычный голосовой ассистент:
- слушает микрофон;
- активируется по wake-word (например, `ассистент`);
- распознает речь через `faster-whisper`;
- отправляет запрос в локальную LLM через `Ollama`;
- озвучивает ответ через `Piper`.

## Что умеет

- Wake-word режим с бипом при активации.
- Диалог без повторного wake-word:
  после ответа ассистент дает `3` секунды на доп. вопрос.
- Фильтрация шума/VAD и ограничения на слишком короткий/тихий ввод.
- История диалога с ограничением по количеству ходов.

## Требования

- Linux (проверялось на окружении с `aplay`/ALSA).
- Python `3.10+` (рекомендуется `3.11+`).
- GPU CUDA для текущих настроек в коде:
  `WhisperModel(..., device="cuda", compute_type="float16")`.
  Если GPU нет, см. раздел "Запуск на CPU".
- Установленный и запущенный `Ollama`.
- Установленный `Piper` + модель голоса.

## Установка зависимостей

1. Системные пакеты:

```bash
sudo apt update
sudo apt install -y python3-venv ffmpeg alsa-utils portaudio19-dev
```

2. Python-пакеты (в venv):

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install numpy requests sounddevice webrtcvad-wheels faster-whisper
```

## Подготовка Ollama

1. Установи Ollama (если не установлен).
2. Запусти сервер (обычно достаточно `ollama serve`).
3. Скачай модель, указанную в `assistant3.py`:

```bash
ollama pull gpt-oss:20b
```

Если модель тяжелая, можно заменить `MODEL_NAME` в `assistant3.py` на более легкую.

## Подготовка Piper

В `assistant3.py` должны быть корректные пути:
- `PIPER_BIN`
- `PIPER_MODEL`

Пример из текущего файла:
- `PIPER_BIN = "/home/user/piper/piper-tts.sh"`
- `PIPER_MODEL = "/home/user/piper/ru_RU-irina-medium.onnx"`

Проверь, что скрипт и модель реально существуют и запускаются.

## Запуск

```bash
source venv/bin/activate
python3 assistant3.py
```

Ожидаемое поведение:
- в консоли: `Жду ключевую фразу...`;
- говоришь wake-word;
- слышишь `бип`;
- говоришь команду;
- ассистент отвечает голосом;
- после ответа снова `бип` и 3 секунды на доп. вопрос.

## Запуск на CPU (если нет CUDA)

В `assistant3.py` замени:
- `device="cuda"` -> `device="cpu"`
- `compute_type="float16"` -> `compute_type="int8"` (или `float32`, но медленнее)

Для обеих моделей:
- `wake_stt`
- `main_stt`

## Частые проблемы

1. Нет звука/бипа/озвучки:
- проверь `aplay -l` и устройство ALSA;
- проверь, что `aplay` установлен (`alsa-utils`);
- проверь права и доступность аудиоустройства.

2. Не срабатывает wake-word:
- уменьшай `WAKE_MIN_RMS`;
- увеличивай `WAKE_MAX_SILENCE_BLOCKS`;
- добавь варианты фраз в `WAKE_PHRASES`.

3. Медленно распознается доп. вопрос:
- уменьшай `FOLLOWUP_MAX_SILENCE_BLOCKS`;
- проверь нагрузку GPU/CPU;
- при CPU используй меньшие модели.

4. Ответы обрываются:
- увеличивай `MAX_RESPONSE_TOKENS`.

5. Слишком много ложных срабатываний:
- повышай `MIN_RMS` и/или `MIN_SPEECH_BLOCKS`;
- увеличивай `VAD_MODE` (более строгий).

## Полезные параметры в `assistant3.py`

- `WAKE_PHRASES` — ключевые слова активации.
- `WAKE_MAX_SILENCE_BLOCKS` — пауза для завершения wake-фразы.
- `CMD_MAX_SILENCE_BLOCKS` — пауза завершения основной команды.
- `FOLLOWUP_START_TIMEOUT_SEC` — окно ожидания начала доп. вопроса.
- `FOLLOWUP_MAX_SILENCE_BLOCKS` — пауза завершения доп. вопроса.
- `MIN_RMS`, `WAKE_MIN_RMS` — пороги громкости.
- `MODEL_NAME` — LLM в Ollama.
- `MAX_RESPONSE_TOKENS` — максимальная длина ответа модели.

