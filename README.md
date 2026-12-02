# Manhwa Helper

Десктопное приложение (PyQt6) для помощи в переводе и редактировании манхв и комиксов в Adobe Photoshop: поиск текстовых областей, OCR, перевод, подбор стиля и оформления текста, экспорт результата обратно в PSD.

> Проект находится в активной разработке. Часть модулей — экспериментальные (сегментация эффектов текста, иерархические модели), часть папок (`experiments/`, `old_archive_v1/`, `unused/`, `debug_*`) — рабочие заметки и архив.

## Возможности

- **Детекция текста** — YOLO-модели (Ultralytics) с нарезкой SAHI для больших страниц; уточнение границ пузырей и масок.
- **OCR** — PaddleOCR, при необходимости EasyOCR, с поддержкой нескольких языков.
- **Перевод** — интеграции с DeepSeek и Perplexity (ключи задаются в `.env`) и через `deep-translator`.
- **Подбор стиля текста** — анализ шрифта, размера, обводки, градиентов и свечения по исходному изображению.
- **Верстка текста** — перенос и расстановка строк с HarfBuzz / FreeType, переносы (pyphen), геометрия пузырей (shapely).
- **Работа с Photoshop** — подключение через COM (pywin32) и WebSocket, генерация JSX-скриптов для создания слоёв.
- **PSD Folder Mode** — чтение и запись PSD-файлов без запущенного Photoshop (psd-tools).
- **Обучение моделей** — скрипты подготовки датасетов и обучения сегментации текста в `training/` и `scripts/`.

## Требования

- Windows 10/11 (для работы с Photoshop через COM нужен Windows).
- Python 3.10 (проект разрабатывался на 3.10).
- Adobe Photoshop — для режима работы с открытым документом (не нужен для PSD Folder Mode).
- Желательно NVIDIA GPU с CUDA для PaddleOCR и YOLO.

## Установка

Рекомендуемый способ — скрипт установки, который ставит зависимости в правильном порядке (сначала PaddlePaddle, затем PyTorch под CUDA, потом остальное):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
.\scripts\install_venv.ps1
```

Если нужно ставить вручную:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Для LLM-функций (опционально):

```powershell
pip install -r requirements-llm.txt
```

## Настройка

Ключи API хранятся в файле `.env` в корне проекта. Он не попадает в git (см. `.gitignore`). Пример:

```env
DEEPSEEK_AUTH_TOKEN=your_deepseek_token
PERPLEXITY_HEADLESS=...
```

Веса моделей (`.pt`, `.onnx`, `.pth`) в репозиторий не входят — положите нужные файлы в `manhwa_models/` вручную.

## Запуск

```powershell
.\.venv\Scripts\Activate.ps1
python main_refactored_v2.py
```

Приложение при старте пишет `crash_trace.txt` (C-стектрейс при аварийном завершении).

## Тесты

```powershell
pip install -r requirements-test.txt
python -m pytest tests/unit -v
```

## Структура проекта

| Папка | Назначение |
|---|---|
| `UI/` | Окна, диалоги, виджеты, холст, воркеры (PyQt6) |
| `application/` | Сервисы приложения: детекция, OCR, экспорт, PSD-папки, текстовые формы |
| `core/` | Ядро: команды (undo/redo), интерфейсы, детектор текста, верстка (`typesetting/`) |
| `infrastructure/` | Адаптеры: YOLO-детекция, OCR-провайдеры, Photoshop, WebSocket |
| `utils/` | Вспомогательные модули: стиль, цвет, OCR, работа с PS, клиенты LLM |
| `config/` | Настройки и фильтры (`app_settings.json`, `redakt_filters.json`) |
| `scripts/` | Утилиты: установка окружения, подготовка датасетов, экспорт в Label Studio |
| `training/` | Обучение моделей сегментации эффектов текста |
| `tests/` | Юнит-тесты и моки |
| `manhwa_models/` | Локальные веса моделей (не в git) |

## Лицензия

Не указана.
