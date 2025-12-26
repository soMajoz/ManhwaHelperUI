import requests
import json


class LLMValidator:
    def __init__(self, provider="openai", api_key="YOUR_KEY"):
        self.provider = provider
        self.api_key = api_key

    def validate_translation(self, ocr_korean, redakt_russian):
        """
        Возвращает True, если текст соответствует, иначе False.
        """
        prompt = (
            f"Является ли русский текст переводом (или смысловым аналогом) корейского текста?\n"
            f"Корейский (OCR): '{ocr_korean}'\n"
            f"Русский (Script): '{redakt_russian}'\n"
            f"Ответь только 'YES' или 'NO'."
        )

        try:
            # ПРИМЕР ДЛЯ OPENAI / OPENROUTER
            if self.provider == "openai":
                # Заглушка, здесь нужен реальный запрос к API
                # response = client.chat.completions.create(...)
                print(f"[LLM] Check: {ocr_korean[:10]}... vs {redakt_russian[:10]}...")
                return True  # Пока возвращаем True для теста

            # ПРИМЕР ДЛЯ OLLAMA (Local)
            elif self.provider == "ollama":
                url = "http://localhost:11434/api/generate"
                data = {
                    "model": "qwen2.5:7b",
                    "prompt": prompt,
                    "stream": False
                }
                resp = requests.post(url, json=data)
                result = resp.json()['response'].strip().upper()
                return "YES" in result

        except Exception as e:
            print(f"[LLM Error] {e}")
            return False  # Fallback

        return True
