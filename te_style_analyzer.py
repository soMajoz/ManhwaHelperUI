# -*- coding: utf-8 -*-
"""
Тестовый стенд для анализа стилей баблов через Ollama (Vision Mode)

Использует:
- ps_bridge: для получения текущей страницы из Photoshop
- YOLO (SAHI): для детекции баблов
- Ollama API: для визуального анализа (Llama 3.2 Vision / LLaVA)

Требования:
    pip install ollama opencv-python numpy pillow
"""
import os
import sys
import json
import cv2
import numpy as np

# Добавляем корневую директорию в sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Попытка импорта локальных модулей
try:
    from utils.ps_bridge import PhotoshopClient
    from utils.detector import BubbleDetector
    from utils.types_struct import BubbleData
except ImportError:
    print("[ERROR] Не найдены модули utils. Убедитесь, что запускаете скрипт из корня проекта.")
    sys.exit(1)

# Импорт Ollama
try:
    import ollama
except ImportError:
    print("[CRITICAL] Библиотека ollama не найдена. Установите: pip install ollama")
    sys.exit(1)


class OllamaStyleAnalyzer:
    """
    Анализатор стилей через локальный API Ollama.
    """

    def __init__(self, model_name="ministral-3:3b"):
        self.model_name = model_name
        print(f"[Ollama] Initialized with model: {self.model_name}")

        try:
            ollama.list()
            print("[Ollama] Connection successful.")
        except Exception as e:
            print(f"[Ollama] ERROR: Could not connect to Ollama. Is it running? ({e})")

    def analyze_bubble(self, bubble_image: np.ndarray) -> dict:
        if bubble_image is None or bubble_image.size == 0:
            return self._default_response()

        try:
            # OpenCV (BGR) -> RGB -> Bytes
            rgb_image = cv2.cvtColor(bubble_image, cv2.COLOR_BGR2RGB)
            is_success, buffer = cv2.imencode(".png", cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR))

            if not is_success:
                return self._default_response()

            image_bytes = buffer.tobytes()
        except Exception as e:
            print(f"[ERROR] Image prep failed: {e}")
            return self._default_response()

        try:
            response = ollama.chat(
                model=self.model_name,
                format='json',
                messages=[{
                    'role': 'user',
                    'content': self._get_prompt_text(),
                    'images': [image_bytes]
                }],
                options={'temperature': 0.1}
            )
            return self._parse_json(response['message']['content'])

        except Exception as e:
            print(f"[ERROR] Ollama request failed: {e}")
            return self._default_response()

    def _get_prompt_text(self):
        return """Analyze the visual style of the text inside this image.
Respond using JSON format ONLY.

Extract these visual features:
- is_gradient: boolean (is the text colored with a gradient?)
- main_color: string (hex code of the primary text color, e.g. #000000)
- has_stroke: boolean (is there an outline around the letters?)
- stroke_color: string (hex code or null)
- has_glow: boolean (is there a glowing effect or shadow?)

Example JSON:
{
  "is_gradient": false,
  "main_color": "#000000",
  "has_stroke": true,
  "stroke_color": "#FFFFFF",
  "has_glow": false
}
"""

    def _parse_json(self, text: str) -> dict:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            try:
                start = text.find("{")
                end = text.rfind("}") + 1
                return json.loads(text[start:end])
            except:
                return self._default_response()

    def _default_response(self) -> dict:
        return {"error": True, "main_color": "#000000", "is_gradient": False}


def extract_bubble(image_path: str, bubble: BubbleData, padding: int = 15) -> np.ndarray:
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")

    h, w = img.shape[:2]
    x1 = max(0, bubble.x - padding)
    y1 = max(0, bubble.y - padding)
    x2 = min(w, bubble.x + bubble.w + padding)
    y2 = min(h, bubble.y + bubble.h + padding)

    return img[y1:y2, x1:x2]


def main():
    print("=" * 80)
    print("Тестовый стенд анализа стилей (Ollama Mode)")
    print("=" * 80)

    # 1. Подключение к Photoshop
    print("\n[1/5] Подключение к Photoshop...")
    ps_client = PhotoshopClient()
    if not ps_client.app:
        print("[ERROR] Photoshop не найден.")
        return
    if ps_client.get_document_count() == 0:
        print("[ERROR] Нет открытых документов.")
        return

    # 2. Сохранение страницы
    print("\n[2/5] Снимок страницы...")
    temp_dir = os.path.join(os.getcwd(), "temp_cache")
    os.makedirs(temp_dir, exist_ok=True)
    scan_path = os.path.join(temp_dir, "test_scan.png")

    saved_path = ps_client.save_temp_view(scan_path)
    if not saved_path:
        print("[ERROR] Ошибка сохранения.")
        return

    # 3. Детекция (YOLO)
    print("\n[3/5] Детекция баблов...")
    model_path = os.path.join(os.getcwd(), "manhwa_models", "manhwa_detect_v4_medium.pt")
    if not os.path.exists(model_path):
        print(f"[ERROR] Нет модели YOLO: {model_path}")
        return

    detector = BubbleDetector(model_path)
    bubbles = detector.detect(saved_path)

    if not bubbles:
        print("[WARNING] Баблы не найдены.")
        return
    print(f"[OK] Найдено: {len(bubbles)}")

    # 4. Инициализация Ollama
    print("\n[4/5] Подключение к Ollama...")
    analyzer = OllamaStyleAnalyzer(model_name="ministral-3:3b")

    # 5. Анализ
    print("\n[5/5] Анализ стилей...")
    print("=" * 80)

    results = []

    for i, bubble in enumerate(bubbles):
        print(f"\nProcessing bubble #{i + 1} (ID: {bubble.id})")

        try:
            crop = extract_bubble(saved_path, bubble)

            # === ВИЗУАЛИЗАЦИЯ (НОВОЕ) ===
            # Создаем уникальное имя окна
            window_name = f"Bubble ID: {bubble.id}"

            # Показываем изображение
            cv2.imshow(window_name, crop)

            # Небольшой хак: перемещаем окна каскадом, чтобы не перекрывали друг друга
            # (Работает не на всех ОС идеально, но полезно)
            cv2.moveWindow(window_name, 50 + (i * 30), 50 + (i * 30))

            # Обновляем GUI (ждем 50 мс, чтобы окно точно отрисовалось)
            cv2.waitKey(50)
            # ============================

            # Анализ
            analysis = analyzer.analyze_bubble(crop)

            print("[Ollama Result]:")
            print(json.dumps(analysis, indent=2))

            results.append({
                "id": bubble.id,
                "box": {"x": bubble.x, "y": bubble.y, "w": bubble.w, "h": bubble.h},
                "style": analysis
            })

        except Exception as e:
            print(f"[ERROR] Bubble #{i + 1} failed: {e}")
            continue

    # Сохранение
    out_file = os.path.join(temp_dir, "style_analysis_results.json")
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nГотово. Результаты: {out_file}")

    # === ОЖИДАНИЕ ПЕРЕД ЗАКРЫТИЕМ ===
    print("\n[INFO] Окна с изображениями открыты.")
    print("[INFO] Нажмите любую клавишу в активном окне изображения, чтобы закрыть их и выйти...")
    cv2.waitKey(0)  # Ждет нажатия клавиши бесконечно
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
