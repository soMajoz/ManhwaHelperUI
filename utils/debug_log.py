import datetime
import os
import threading


# Единая точка логирования для сложных сценариев (PSD Folder, экспорт, редакт и т.п.).
# Пишем в тот же файл, что и ExportService, чтобы порядок событий был в одном месте.
_DEBUG_LOG_FILE = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "export_debug.log",
)


def debug_log(tag: str, message: str) -> None:
    """
    Усиленный логгер для отладки крашей:
    - Формат: [TIMESTAMP] [TID:thread_id] [TAG] message
    - Принудительно сбрасывает буфер на диск (flush + fsync).
    - Безопасен (не бросает исключений).
    """
    try:
        tid = threading.get_ident()
        now = datetime.datetime.now()
        # [TIMESTAMP] [THREAD_ID] [TAG] message
        timestamp = now.strftime("%H:%M:%S.%f")[0:-3]
        
        line = f"[{timestamp}] [TID:{tid}] [{tag}] {message}\n"
        
        with open(_DEBUG_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
    except Exception:
        pass
