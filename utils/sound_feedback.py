# -*- coding: utf-8 -*-
"""
Звуковая обратная связь по окончанию действий кнопок.
По умолчанию — системный звук Windows; кастомизация через WAV в config/sounds.
"""

import os
import sys


def _config_sounds_dir() -> str:
    """Путь к папке config/sounds (рядом с корнем проекта)."""
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, "config", "sounds")


def play_action_sound(action_key: str) -> None:
    """
    Воспроизвести звук по окончанию действия.
    1) config/sounds/<action_key>.wav — если есть, играем его
    2) config/sounds/done.wav — общий звук по умолчанию для всех кнопок
    3) Иначе — системный звук Windows (MessageBeep)

    action_key: scan_done, redakt_loaded, paste_redakt_done, export_done, styles_done, clean_done
    """
    sounds_dir = _config_sounds_dir()
    path_by_action = os.path.join(sounds_dir, f"{action_key}.wav")
    path_done = os.path.join(sounds_dir, "done.wav")

    path_to_play = None
    if os.path.isfile(path_by_action):
        path_to_play = path_by_action
    elif os.path.isfile(path_done):
        path_to_play = path_done

    if path_to_play:
        try:
            if sys.platform == "win32":
                import winsound
                winsound.PlaySound(path_to_play, winsound.SND_FILENAME | winsound.SND_ASYNC)
            else:
                _play_with_qt(path_to_play)
        except Exception as e:
            _fallback_beep(e, path_to_play)
    else:
        _fallback_beep(None, None)


def _fallback_beep(err: Exception, path: str) -> None:
    """Системный звук по умолчанию (Windows)."""
    try:
        if sys.platform == "win32":
            import winsound
            winsound.MessageBeep(winsound.MB_OK)
        else:
            _play_with_qt(None)
    except Exception:
        pass


def _play_with_qt(wav_path: str) -> None:
    """Воспроизведение через Qt (кроссплатформенно, если доступен QtMultimedia)."""
    try:
        from PyQt6.QtMultimedia import QSoundEffect
        from PyQt6.QtCore import QUrl
        if not wav_path or not os.path.isfile(wav_path):
            return
        effect = QSoundEffect()
        effect.setSource(QUrl.fromLocalFile(wav_path))
        effect.play()
    except ImportError:
        pass
