import numpy as np
import os
from typing import List, Dict, Tuple, Any

# Попытка импорта тяжелых библиотек
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None
    print("[Validator] Warning: 'sentence-transformers' not installed. Vector matching disabled.")

class VectorBatchValidator:
    def __init__(self):
        self.model = None
        if SentenceTransformer:
            try:
                # Мультиязычная модель (хорошо работает для ру/en/корейского контекста)
                print("[Validator] Loading embedding model...", flush=True)
                self.model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')
                print("[Validator] Model loaded.", flush=True)
            except Exception as e:
                print(f"[Validator] Model load error: {e}")

    def align_sequences(self, bubble_texts: List[str], line_texts: List[str], threshold: float = 0.3) -> List[Dict]:
        """
        АЛГОРИТМ ГЛОБАЛЬНОГО ВЫРАВНИВАНИЯ (Needleman-Wunsch).
        Находит лучший путь сопоставления с учетом порядка и пропусков.
        Возвращает список совпавших индексов: [{"bubble_idx": i, "line_idx": j, "score": s}, ...]
        Сортировка по порядку баблов.
        """
        if not self.model or not bubble_texts or not line_texts:
            return []

        # 1. Векторизация
        ocr_texts = [f"query: {str(t).strip()}" for t in bubble_texts]
        script_texts = [f"passage: {str(t).strip()}" for t in line_texts]

        # Нормализация эмбеддингов для косинусного сходства через скалярное произведение
        ocr_emb = self.model.encode(ocr_texts, normalize_embeddings=True)
        scr_emb = self.model.encode(script_texts, normalize_embeddings=True)

        # 2. Матрица Сходства (Similarity Matrix)
        # sim_matrix[i][j] = насколько баббл i похож на строку j
        sim_matrix = np.inner(ocr_emb, scr_emb)

        n = len(bubble_texts)
        m = len(line_texts)

        # 3. Динамическое программирование (DP)
        dp = np.zeros((n + 1, m + 1))

        # Штраф за пропуск (GAP PENALTY).
        # -0.2 : Золотая середина для плохого OCR
        GAP_PENALTY = -0.2

        # Инициализация краев
        for i in range(1, n + 1): dp[i][0] = i * GAP_PENALTY
        for j in range(1, m + 1): dp[0][j] = j * GAP_PENALTY

        # Заполнение таблицы
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                score = sim_matrix[i - 1][j - 1]
                match = dp[i - 1][j - 1] + score
                skip_bubble = dp[i - 1][j] + GAP_PENALTY
                skip_script = dp[i][j - 1] + GAP_PENALTY
                dp[i][j] = max(match, skip_bubble, skip_script)

        # 4. Обратный ход (Backtrace)
        i, j = n, m
        matches = []

        while i > 0 and j > 0:
            score = sim_matrix[i - 1][j - 1]
            current_val = dp[i][j]
            is_match = np.isclose(current_val, dp[i - 1][j - 1] + score)

            # Порог "минимум похожести" для матча
            if is_match and score > threshold:
                matches.append({
                    "bubble_idx": i - 1,
                    "line_idx": j - 1,
                    "score": float(score)
                })
                i -= 1
                j -= 1
            elif np.isclose(current_val, dp[i - 1][j] + GAP_PENALTY):
                i -= 1 # Пропустили баббл
            else:
                j -= 1 # Пропустили строку

        matches.reverse()
        print(f"[Aligner] Aligned {len(matches)} pairs using Needleman-Wunsch indices.")
        return matches

    def match_batch(self, bubbles, redakt_lines):
        """Старый метод для обратной совместимости, если где-то вызывается"""
        return self.align_sequences(bubbles, redakt_lines)


# Обертка для совместимости (чтобы не менять MainWindow)
class ValidationEngine:
    def __init__(self):
        # Инициализируем новый векторный валидатор
        self.validator = VectorBatchValidator()

    def batch_match(self, bubbles, redakt_lines):
        # Проксируем вызов в новый алгоритм
        return self.validator.align_sequences(bubbles, redakt_lines)


# Глобальный инстанс
validation_engine = ValidationEngine()


def is_vector_available() -> bool:
    """Проверить, доступно ли векторное сопоставление (sentence-transformers и модель загружены)."""
    try:
        eng = validation_engine
        val = getattr(eng, "validator", None)
        return val is not None and getattr(val, "model", None) is not None
    except Exception:
        return False
