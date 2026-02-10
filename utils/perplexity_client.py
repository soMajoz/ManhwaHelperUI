# -*- coding: utf-8 -*-
"""
Perplexity MCP Client
Вызов Perplexity через perplexity-mcp-zerver (MCP over stdio).
Используется для Paste Redakt (AI) — соотнесение редакта с текстом в баблах.

Один браузер на всё приложение: MCP-процесс запускается при первом запросе и живёт
до вызова shutdown_perplexity() (при закрытии приложения).
Отладка: PERPLEXITY_HEADLESS=false — видимое окно браузера.
Быстрый ввод: PERPLEXITY_FAST_INPUT=true в .env — ввод текста через JS без эмуляции клавиатуры.
"""

import os
import json
import subprocess
import sys
from typing import Optional

# Один процесс MCP на всё приложение (браузер не перезапускается между чанками)
_mcp_proc: Optional[subprocess.Popen] = None
_mcp_next_id = 2


def _find_perplexity_server() -> Optional[str]:
    """Путь к build/main.js perplexity-mcp-zerver (рядом с проектом)."""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for base in (project_root, os.getcwd()):
        main_js = os.path.join(base, "perplexity-mcp-zerver", "build", "main.js")
        if os.path.isfile(main_js):
            return main_js
        # Fallback: src/main.ts (bun может запустить ts напрямую)
        main_ts = os.path.join(base, "perplexity-mcp-zerver", "src", "main.ts")
        if os.path.isfile(main_ts):
            return main_ts
    return None


def _read_json_line(stream) -> Optional[dict]:
    """Прочитать одну строку JSON из потока (newline-delimited JSON)."""
    line = stream.readline()
    if not line:
        return None
    line = line.strip()
    if not line:
        return _read_json_line(stream)
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return None


def _ensure_env() -> None:
    """Подгрузить .env в текущий процесс (для PERPLEXITY_HEADLESS и т.д.)."""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(project_root, ".env"))
    except ImportError:
        pass


def _start_mcp_process() -> bool:
    """Запустить MCP-процесс один раз; инициализировать. Возвращает True при успехе."""
    global _mcp_proc, _mcp_next_id
    main_path = _find_perplexity_server()
    if not main_path:
        print("[PerplexityClient] perplexity-mcp-zerver not found (build/main.js or src/main.ts)", flush=True)
        return False
    is_ts = main_path.endswith(".ts")
    if is_ts:
        cmd = ["bun", "run", main_path]
    else:
        cmd = ["bun", main_path]
    env = os.environ.copy()
    env["MCP_MODE"] = "1"
    headless_val = env.get("PERPLEXITY_HEADLESS", "true").strip().lower()
    env["PERPLEXITY_HEADLESS"] = "false" if headless_val in ("false", "0") else "true"
    print("[PerplexityClient] Starting MCP (PERPLEXITY_HEADLESS=%s, cwd=%s)" % (env["PERPLEXITY_HEADLESS"], os.path.dirname(os.path.dirname(main_path))), flush=True)
    cwd = os.path.dirname(os.path.dirname(main_path))
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            cwd=cwd,
            env=env,
        )
    except Exception as e:
        if not is_ts:
            try:
                cmd = ["node", main_path]
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1, cwd=cwd, env=env)
            except Exception as e2:
                print(f"[PerplexityClient] Failed to start server: {e2}", flush=True)
                return False
        else:
            print(f"[PerplexityClient] Failed to start server: {e}", flush=True)
            return False
    init_req = {
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2024-11-05", "capabilities": {"roots": {"listChanged": True}, "sampling": {}}, "clientInfo": {"name": "ManhwaHelperUI", "version": "1.0.0"}},
    }
    proc.stdin.write(json.dumps(init_req) + "\n")
    proc.stdin.flush()
    init_resp = _read_json_line(proc.stdout)
    if not init_resp or "result" not in init_resp:
        err = init_resp.get("error", {}) if isinstance(init_resp, dict) else {}
        print(f"[PerplexityClient] Initialize failed: {err}", flush=True)
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            proc.kill()
        return False
    notif = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    proc.stdin.write(json.dumps(notif) + "\n")
    proc.stdin.flush()
    _mcp_proc = proc
    _mcp_next_id = 2
    print("[Paste Redakt] Perplexity MCP: one browser started, will reuse for all chunks.", flush=True)
    return True


def shutdown_perplexity() -> None:
    """Закрыть MCP-процесс и браузер. Вызывать при выходе из приложения."""
    global _mcp_proc
    if _mcp_proc is None:
        return
    try:
        if _mcp_proc.stdin and not _mcp_proc.stdin.closed:
            _mcp_proc.stdin.close()
        _mcp_proc.terminate()
        _mcp_proc.wait(timeout=5)
    except Exception:
        try:
            _mcp_proc.kill()
        except Exception:
            pass
    _mcp_proc = None
    print("[PerplexityClient] MCP process and browser closed.", flush=True)


def ask_perplexity(query: str, timeout_seconds: int = 120) -> str:
    """
    Отправить запрос в Perplexity через MCP. Один браузер переиспользуется между вызовами.
    Запрос должен быть одной строкой: MCP вводит его в поле ввода, символ \\n отправляет форму.

    Args:
        query: Текст запроса для Perplexity (переносы заменяются на пробел).
        timeout_seconds: Таймаут на весь запрос (включая браузер).

    Returns:
        Текст ответа. Пустая строка при ошибке.
    """
    global _mcp_proc, _mcp_next_id
    _ensure_env()
    if not query or not query.strip():
        print("[PerplexityClient] ERROR: query is empty", flush=True)
        return ""
    query = " ".join((query or "").split())
    if _mcp_proc is None or _mcp_proc.poll() is not None:
        if not _start_mcp_process():
            return ""
    call_id = _mcp_next_id
    _mcp_next_id += 1
    proc = _mcp_proc
    call_req = {
        "jsonrpc": "2.0", "id": call_id, "method": "tools/call",
        "params": {"name": "chat_perplexity", "arguments": {"message": query}},
    }
    try:
        proc.stdin.write(json.dumps(call_req) + "\n")
        proc.stdin.flush()
    except (BrokenPipeError, OSError) as e:
        print(f"[PerplexityClient] MCP process died: {e}", flush=True)
        _mcp_proc = None
        return ""
    call_resp = None
    for _ in range(500):
        line_resp = _read_json_line(proc.stdout)
        if not line_resp:
            break
        if line_resp.get("id") == call_id:
            call_resp = line_resp
            break
        if "result" in line_resp or "error" in line_resp:
            call_resp = line_resp
            break
    if not call_resp:
        stderr = proc.stderr.read() if proc.stderr else ""
        print(f"[PerplexityClient] No response for call id={call_id}. stderr: {stderr[:500]}", flush=True)
        return ""
    if "error" in call_resp:
        print(f"[PerplexityClient] tools/call error: {call_resp['error']}", flush=True)
        return ""
    result = call_resp.get("result", {})
    content = result.get("content", [])
    texts = [item.get("text", "") for item in content if isinstance(item, dict) and item.get("type") == "text"]
    raw_text = "\n".join(texts).strip() if texts else ""

    def _extract_mapping_text(s: str) -> str:
        out = (s or "").strip()
        if not out:
            return ""
        try:
            parsed = json.loads(out)
            if isinstance(parsed, dict) and "response" in parsed:
                return (parsed.get("response") or "").strip()
        except (json.JSONDecodeError, TypeError):
            pass
        first = out.find("{")
        last = out.rfind("}")
        if first != -1 and last > first:
            try:
                parsed = json.loads(out[first : last + 1])
                if isinstance(parsed, dict) and "response" in parsed:
                    return (parsed.get("response") or "").strip()
            except (json.JSONDecodeError, TypeError):
                pass
        return out

    extracted = _extract_mapping_text(raw_text)
    if not extracted and texts:
        for block in texts:
            extracted = _extract_mapping_text((block or "").strip())
            if extracted:
                break
    if not extracted:
        extracted = raw_text
    extracted = (extracted or "").strip()
    try:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        debug_json = os.path.join(project_root, "debug_perplexity.json")
        debug_txt = os.path.join(project_root, "debug_perplexity.txt")
        with open(debug_json, "w", encoding="utf-8") as f:
            json.dump({
                "sent_query_length": len(query), "sent_query_preview": query[:500] + ("..." if len(query) > 500 else ""),
                "raw_response": call_resp, "extracted_text": extracted, "extracted_length": len(extracted),
            }, f, ensure_ascii=False, indent=2)
        with open(debug_txt, "w", encoding="utf-8") as f:
            f.write("# === SENT TO MODEL (message) ===\n\n" + query + "\n\n# === EXTRACTED RESPONSE ===\n\n" + (extracted or "(empty)"))
    except Exception as e:
        print(f"[PerplexityClient] Failed to write debug_perplexity: {e}", flush=True)
    return extracted
