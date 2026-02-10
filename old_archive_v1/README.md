# old_archive_v1 — архив до рефакторинга

Код до перехода на **main_refactored_v2**. Сохранён для справки, не используется активным приложением.

## Актуальный стартер

**main_refactored_v2.py** в корне проекта.

## Содержимое архива

| Файл | Описание |
|------|----------|
| `main.py` | Старая точка входа (legacy MainWindow) |
| `main_refactored.py` | Промежуточная точка входа (DI + legacy MainWindow) |
| `UI_legacy/main_window.py` | Legacy MainWindow (монолитный UI) |
| `UI_legacy/workers.py` | ScanWorker, SmartPasteWorker |
| `UI_legacy/perplexity_worker.py` | PerplexityWorker (отключён) |

## Запуск архива (при необходимости)

Из корня проекта:

```bash
python -m old_archive_v1.main
# или
python -m old_archive_v1.main_refactored
```

Архив зависит от `UI.canvas`, `UI.dialogs`, `utils.*` в основном проекте.
