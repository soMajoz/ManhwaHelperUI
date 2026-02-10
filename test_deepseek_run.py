# -*- coding: utf-8 -*-
"""Тестовый запуск DeepSeek API: проверка работоспособности."""
import sys
import os

# UTF-8 в консоли Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

# Корень проекта в PYTHONPATH
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.deepseek_client import ask_deepseek

def main():
    print("Testing DeepSeek API...")
    prompt = "Reply with one number only: what is 2+2?"
    try:
        response = ask_deepseek(prompt, timeout_seconds=60)
    except Exception as e:
        print("Error:", e)
        import traceback
        traceback.print_exc()
        return 1
    print("Prompt:", prompt)
    print("Response:", response if response else "(empty)")
    if response:
        print("OK: DeepSeek is working.")
        return 0
    print("FAIL: No response from DeepSeek.")
    return 1

if __name__ == "__main__":
    sys.exit(main())
