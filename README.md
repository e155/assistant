# Голосовой ассистент (`assistant.py`)

Локальный русскоязычный голосовой ассистент с:
- wake-word активацией;
- распознаванием речи через `faster-whisper`;
- ответами через `Ollama`;
- озвучкой через `Piper`;
- веб-поиском через локальный `SearXNG` и суммаризацией найденного.

## Что умеет сейчас

- Ждет ключевую фразу (`ассистент`, `компьютер`, и др.).
- После активации подает звуковой сигнал и принимает команду.
- Поддерживает доп. вопросы без повторного wake-word (окно `3` сек).
- Ведет историю диалога в `history.txt`.
- По команде вида `найди в интернет ...` выполняет поиск через `SearXNG`, читает страницы и делает краткую сводку через `Ollama`.

## Структура проекта

- `assistant.py` — основной скрипт ассистента.
- `requirements.txt` — Python-зависимости.
- `docker-compose.yml` — запуск локального `SearXNG`.
- `searxng/settings.yml` — минимальная конфигурация `SearXNG` (включены `json`/`rss` форматы).

## Требования

- Linux (ALSA / `aplay`).
- Python `3.10+` (лучше `3.11+`).
- `Ollama` (локально запущенный сервер).
- `Piper` + русская модель голоса.
- Для текущих настроек STT в `assistant.py` нужен CUDA GPU:
  `STT_DEVICE="cuda"`, `STT_COMPUTE_TYPE="float16"`.
  Без GPU можно переключить на CPU (см. ниже).

## Установка

1. Системные пакеты:

```bash
sudo apt update
sudo apt install -y python3-venv ffmpeg alsa-utils portaudio19-dev docker-compose-plugin
```

2. Python-зависимости:

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Настройка Ollama

1. Запусти сервер:

```bash
ollama serve
```

2. Скачай модель, указанную в `assistant.py` (`MODEL_NAME = "gpt-oss:20b"`):

```bash
ollama pull gpt-oss:20b
```

Если используешь другую модель, измени `MODEL_NAME` в `assistant.py`.

## Настройка Piper

Проверь пути в `assistant.py`:

- `PIPER_BIN = "/home/user/piper/piper-tts.sh"`
- `PIPER_MODEL = "/home/user/piper/ru_RU-irina-medium.onnx"`

Они должны соответствовать твоей установке `Piper`.

## Запуск SearXNG (для веб-поиска)

Сервис поиска ожидается на `http://localhost:8081`.

```bash
docker compose up -d
```

Проверка:

```bash
curl "http://localhost:8081/search?q=test&format=json"
```

Если `SearXNG` не запущен, обычный диалог через `Ollama` продолжит работать, но команда поиска будет возвращать ошибку.

## Запуск ассистента

```bash
source venv/bin/activate
python3 assistant.py
```

Ожидаемое поведение:
- консоль пишет, что ассистент запущен;
- ассистент ждет wake-фразу;
- после распознавания — `бип`;
- принимает команду и озвучивает ответ;
- затем дает `3` секунды на доп. вопрос.

## Команда веб-поиска

Чтобы запустить поиск, скажи фразу в формате:

- `найди в интернет погода в москве`
- `найди в интернете последние новости по ...`

Ассистент:
- обращается к `SearXNG`;
- берет результаты;
- пытается скачать текст страниц;
- делает краткую сводку через `Ollama`.

## Важные параметры в `assistant.py`

- `MODEL_NAME`, `OLLAMA_URL` — LLM и адрес Ollama.
- `SEARXNG_URL` — адрес локального поиска.
- `PIPER_BIN`, `PIPER_MODEL` — TTS.
- `WAKE_PHRASES` — фразы активации.
- `WAKE_TIMEOUT_SEC` — таймаут ожидания wake-фразы.
- `FOLLOWUP_START_TIMEOUT_SEC` — окно для доп. вопроса.
- `MIN_RMS`, `WAKE_MIN_RMS`, `VAD_MODE` — чувствительность/шум.
- `SEARCH_RESULTS`, `SEARCH_MAX_PAGES_TO_READ` — глубина веб-поиска.
- `HISTORY_PATH` — файл истории (`history.txt`).

## Запуск на CPU (если нет CUDA)

В `assistant.py` поменяй:

- `STT_DEVICE = "cpu"`
- `STT_COMPUTE_TYPE = "int8"` (или `float32`, но медленнее)

При необходимости также можно уменьшить модели:

- `WAKE_STT_MODEL` (например, `tiny`/`base`)
- `MAIN_STT_MODEL` (например, `base`)

## Частые проблемы

1. Нет звука / не воспроизводится бип / TTS:
- проверь `aplay -l`;
- убедись, что установлен `alsa-utils`;
- проверь корректность `PIPER_BIN` и `PIPER_MODEL`.

2. Не срабатывает wake-word:
- снизь `WAKE_MIN_RMS`;
- увеличь `WAKE_MAX_SILENCE_BLOCKS`;
- добавь варианты в `WAKE_PHRASES`.

3. Команда поиска не работает:
- проверь `docker compose ps`;
- проверь `SEARXNG_URL` (`http://localhost:8081/search`);
- проверь, что `searxng/settings.yml` разрешает `json`/`rss`.

4. Медленная работа STT:
- переключи STT на CPU-параметры (или наоборот на GPU);
- используй более легкие модели `WAKE_STT_MODEL` / `MAIN_STT_MODEL`.
