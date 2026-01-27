# -*- coding: utf-8 -*-
"""
Исправленный скрипт для Windows + RTX 40xx
Принудительно отключает FP8 и использует BF16/FP16
"""
import os
import sys

# Оптимизация для Windows
os.environ["CUDA_LAUNCH_BLOCKING"] = "0"  # Только для отладки ставьте 1
# Критически важно для Windows: отключаем Triton и FP8
os.environ["DISABLE_TRITON"] = "1"
os.environ["DISABLE_FP8"] = "1"
# Заставляем transformers использовать стандартный путь
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

import json
import cv2
import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor, AutoConfig, AutoModelForImageTextToText

# Добавляем путь к проекту
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from utils.ps_bridge import PhotoshopClient
    from utils.detector import BubbleDetector
    from utils.types_struct import BubbleData
except ImportError:
    print("[WARNING] Utils modules not found. Running in standalone mode if possible.")


class MistralStyleAnalyzer:
    def __init__(self, model_path=None, repo_id=None):
        self.repo_id = repo_id or "mistralai/Ministral-3-3B-Instruct-2512"
        self.model_path = model_path or "./models/ministral-3-3b-instruct"
        self.model = None
        self.processor = None

        # Загрузка
        self._load_model()

    def _load_model(self):
        print(f"[Mistral] Loading from {self.model_path}...")
        try:
            # 1. Загрузка процессора
            self.processor = AutoProcessor.from_pretrained(
                self.model_path if os.path.exists(self.model_path) else self.repo_id,
                use_fast=False,
                trust_remote_code=True
            )

            # 2. ХАК ДЛЯ WINDOWS: Чистим конфиг от FP8
            # Загружаем конфиг отдельно
            config_path = self.model_path if os.path.exists(self.model_path) else self.repo_id
            config = AutoConfig.from_pretrained(config_path, trust_remote_code=True)

            # Удаляем любые упоминания квантования, чтобы transformers
            # не пытался запустить сломанные на Windows FP8 ядра
            if hasattr(config, "quantization_config"):
                print("[Mistral] Removing FP8 quantization config for Windows compatibility...")
                delattr(config, "quantization_config")

            # Принудительно ставим bfloat16 (лучше для RTX 40xx) или float16
            dtype_to_use = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            print(f"[Mistral] Using dtype: {dtype_to_use}")

            config.torch_dtype = dtype_to_use

            # 3. Загрузка модели
            print("[Mistral] Loading model weights (this might take a moment to dequantize)...")
            self.model = AutoModelForImageTextToText.from_pretrained(
                config_path,
                config=config,  # Передаем "чистый" конфиг
                torch_dtype=dtype_to_use,  # Явно указываем dtype
                device_map="cuda:0",  # Сразу на GPU
                trust_remote_code=True,
                low_cpu_mem_usage=True
            )

            self.model.eval()
            print("[Mistral] Model loaded successfully!")

        except Exception as e:
            print(f"[CRITICAL] Load failed: {e}")
            raise e

    def analyze_bubble(self, bubble_image: np.ndarray) -> dict:
        if self.model is None: return self._default_response()

        # Подготовка изображения
        h, w = bubble_image.shape[:2]
        if h > 1500 or w > 1500:
            scale = 1500 / max(h, w)
            bubble_image = cv2.resize(bubble_image, None, fx=scale, fy=scale)

        pil_image = Image.fromarray(cv2.cvtColor(bubble_image, cv2.COLOR_BGR2RGB))

        # Промпт
        messages = [{
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": self._get_prompt_text()}
            ]
        }]

        # Инференс
        try:
            text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = self.processor(text=text, images=[pil_image], return_tensors="pt")

            # Перенос на GPU
            device = self.model.device
            inputs = {k: v.to(device) for k, v in inputs.items()}

            # Приведение типов для картинок (важно для BF16)
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(dtype=self.model.dtype)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=250,
                    temperature=0.1,  # Низкая температура для JSON
                    do_sample=False,
                    pad_token_id=self.processor.tokenizer.eos_token_id
                )

            # Декодинг
            generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
            response = self.processor.decode(generated_ids, skip_special_tokens=True)
            return self._parse_json(response)

        except Exception as e:
            print(f"[ERROR] Inference failed: {e}")
            return self._default_response()

    def _get_prompt_text(self):
        return """Analyze the text style. Return ONLY valid JSON:
{
  "is_gradient": false,
  "main_color": "#HEX",
  "has_stroke": false,
  "stroke_color": "#HEX",
  "has_glow": false
}"""

    def _parse_json(self, text):
        try:
            text = text.replace("```json", "").replace("```", "").strip()
            return json.loads(text[text.find("{"):text.rfind("}") + 1])
        except:
            return self._default_response()

    def _default_response(self):
        return {"error": True, "main_color": "#000000"}


# --- MAIN BLOCK ---
if __name__ == "__main__":
    # Тестовый запуск
    analyzer = MistralStyleAnalyzer()
    # Создаем черный квадрат для теста
    dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
    print(analyzer.analyze_bubble(dummy_img))
