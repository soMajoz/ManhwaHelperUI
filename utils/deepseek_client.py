# -*- coding: utf-8 -*-
"""
DeepSeek API Client (замена Perplexity для Paste Redakt).
Использует https://github.com/xtekky/deepseek4free — быстрый HTTP API без браузера.

Токен: переменная окружения DEEPSEEK_AUTH_TOKEN (значение из localStorage userToken на chat.deepseek.com).
Установка: pip install "git+https://github.com/xtekky/deepseek4free.git"
"""

import os
import sys
import json
from typing import Optional

# Ленивый импорт — если пакет не установлен, ask_deepseek вернёт пустую строку и сообщение в консоль
_api: Optional[object] = None


def _load_env_token():
    """Загрузить DEEPSEEK_AUTH_TOKEN из .env: сначала через python-dotenv, затем ручной парсинг."""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # 1) python-dotenv (если установлен)
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(project_root, ".env"))
    except ImportError:
        pass
    if os.environ.get("DEEPSEEK_AUTH_TOKEN", "").strip():
        return
    # 2) Ручное чтение .env (на случай, когда приложение запущено из другого venv без dotenv)
    for base in (project_root, os.getcwd()):
        env_path = os.path.join(base, ".env")
        if not os.path.isfile(env_path):
            continue
        try:
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if "=" in line:
                        key, _, value = line.partition("=")
                        key = key.strip()
                        if key == "DEEPSEEK_AUTH_TOKEN":
                            value = value.strip().strip('"').strip("'")
                            if value:
                                os.environ["DEEPSEEK_AUTH_TOKEN"] = value
                                return
        except Exception:
            continue


def _get_api():
    global _api
    if _api is not None:
        return _api
    _load_env_token()
    token = os.environ.get("DEEPSEEK_AUTH_TOKEN", "").strip()
    if not token:
        print("[DeepSeek] DEEPSEEK_AUTH_TOKEN not set. Set it or paste token from chat.deepseek.com (Local Storage -> userToken -> value)", flush=True)
        return None
    # Подставить temp_deepseek4free в path, если dsk не установлен в текущем интерпретаторе
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dsk_parent = os.path.join(project_root, "temp_deepseek4free")
    if os.path.isdir(dsk_parent) and dsk_parent not in sys.path:
        sys.path.insert(0, dsk_parent)
    try:
        from dsk.api import DeepSeekAPI
        _api = DeepSeekAPI(token)
        return _api
    except ImportError as e:
        print("[DeepSeek] Package 'dsk' not installed. Add temp_deepseek4free to path or run: pip install -e temp_deepseek4free (in .venv or .venv1)", flush=True)
        return None


def ask_deepseek(prompt: str, timeout_seconds: int = 120) -> str:
    """
    Отправить запрос в DeepSeek API (без браузера, быстрее Perplexity MCP).

    Args:
        prompt: Текст запроса (BUBBLES + REDAKT + TASK в одном сообщении).
        timeout_seconds: Таймаут (для совместимости; DeepSeek API не блокирует по таймауту так же).

    Returns:
        Текст ответа модели. Пустая строка при ошибке или отсутствии токена.
    """
    api = _get_api()
    if not api:
        return ""

    if not prompt or not prompt.strip():
        print("[DeepSeek] Empty prompt", flush=True)
        return ""

    try:
        chat_id = api.create_chat_session()
        text_parts = []
        for chunk in api.chat_completion(chat_id, prompt, thinking_enabled=False):
            if chunk.get("type") == "text" and chunk.get("content"):
                text_parts.append(chunk["content"])
        response = "".join(text_parts).strip()
        if not response and not text_parts:
            print("[DeepSeek] No text chunks in response (check API/curl-cffi version)", flush=True)

        # Отладка: сохранить запрос и ответ в debug_perplexity.* (тот же формат, что раньше)
        try:
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            debug_json = os.path.join(project_root, "debug_perplexity.json")
            debug_txt = os.path.join(project_root, "debug_perplexity.txt")
            with open(debug_json, "w", encoding="utf-8") as f:
                json.dump({
                    "provider": "deepseek",
                    "sent_query_length": len(prompt),
                    "sent_query_preview": prompt[:500] + ("..." if len(prompt) > 500 else ""),
                    "extracted_text": response,
                    "extracted_length": len(response),
                }, f, ensure_ascii=False, indent=2)
            with open(debug_txt, "w", encoding="utf-8") as f:
                f.write("# === SENT TO MODEL ===\n\n")
                f.write(prompt)
                f.write("\n\n# === RESPONSE ===\n\n")
                f.write(response or "(empty)")
        except Exception as e:
            print(f"[DeepSeek] Failed to write debug_perplexity: {e}", flush=True)

        return response

    except Exception as e:
        try:
            from dsk.api import AuthenticationError, RateLimitError, NetworkError, APIError
            if isinstance(e, AuthenticationError):
                print("[DeepSeek] Auth failed. Check DEEPSEEK_AUTH_TOKEN (chat.deepseek.com -> F12 -> Application -> Local Storage -> userToken -> value)", flush=True)
            elif isinstance(e, RateLimitError):
                print("[DeepSeek] Rate limit. Wait a moment.", flush=True)
            elif isinstance(e, (NetworkError, APIError)):
                print(f"[DeepSeek] API error: {e}", flush=True)
            else:
                raise
        except Exception:
            print(f"[DeepSeek] Error: {e}", flush=True)
        import traceback
        traceback.print_exc()
        return ""
