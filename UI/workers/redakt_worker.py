# -*- coding: utf-8 -*-
"""
Redakt Workers - Фоновая загрузка и сопоставление редакта (AI через Perplexity MCP, Vector через эмбеддинги)
"""

import os
import re
import cv2
from typing import List, Optional, Any

from PyQt6.QtCore import QThread, pyqtSignal


# Максимум баблов в одном запросе к нейросети
REDAKT_CHUNK_BUBBLES = 20
# Дополнительных строк редакта поверх числа баблов в чанке (как в ТЗ: N баблов + 5 строк)
REDAKT_EXTRA_LINES = 5

# Знаки препинания, убираемые при векторном сравнении (сильно влияют на эмбеддинги)
PUNCT_FOR_COMPARE = "?!.,;:"


def _is_only_punctuation(s: str) -> bool:
    """Строка состоит только из ?!. (и пробелов/звёздочек в начале)? Такие баблы/строки не трогаем."""
    t = str(s or "").strip().lstrip("*").strip()
    if not t:
        return True
    return all(c in "?!." or c.isspace() for c in t) and any(c in "?!." for c in t)


def _normalize_for_compare(s: str) -> str:
    """Убрать ?!., и т.п. для векторного сравнения (со стороны редакта и OCR)."""
    if not s:
        return ""
    t = str(s or "").strip().lstrip("*").strip()
    for c in PUNCT_FOR_COMPARE:
        t = t.replace(c, " ")
    return " ".join(t.split())


class RedaktLoadWorker(QThread):
    """
    Worker для загрузки редакта (особенно .docx файлов)
    """
    # Signals
    finished = pyqtSignal(bool, str, int)  # success, message, count
    error = pyqtSignal(str)  # error_message
    progress = pyqtSignal(str)  # status_message
    
    def __init__(self, redakt_manager, file_path: str):
        super().__init__()
        self.redakt_manager = redakt_manager
        self.file_path = file_path
        self._is_cancelled = False
    
    def run(self):
        """Загрузка файла редакта"""
        try:
            if self._is_cancelled:
                return
            
            self.progress.emit("Loading redakt file...")
            
            success, msg, count = self.redakt_manager.load_file(self.file_path)
            
            if not self._is_cancelled:
                self.finished.emit(success, msg, count)
        
        except Exception as e:
            if not self._is_cancelled:
                self.error.emit(str(e))
    
    def cancel(self):
        """Отменить операцию"""
        self._is_cancelled = True


class RedaktMatchWorker(QThread):
    """
    Worker для соотнесения редакта с текстом в баблах через Perplexity (MCP).
    Логика: баблы от начала скана до конца; редакт подаётся чанками (N баблов + 5 строк);
    пустые баблы заполняются через PaddleOCR при наличии image_path и ocr_service.
    """
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(int, int, str)

    def __init__(
        self,
        redakt_manager,
        bubbles: list,
        image_path: Optional[str] = None,
        ocr_service: Optional[Any] = None,
        validation_engine=None,
    ):
        super().__init__()
        self.redakt_manager = redakt_manager
        self.bubbles = bubbles
        self.image_path = image_path
        self.ocr_service = ocr_service
        self.validation_engine = validation_engine
        self._is_cancelled = False

    def run(self):
        try:
            print("[Paste Redakt] RedaktMatchWorker.run() started")
            if self._is_cancelled:
                print("[Paste Redakt] worker cancelled at start")
                return
            if not self.redakt_manager.lines:
                self.error.emit("No redakt loaded")
                return
            if not self.bubbles:
                self.error.emit("No bubbles to paste redakt to")
                return

            # 1. Сортировка баблов: сверху-вниз, слева-направо (порядок скана)
            sorted_bubbles = sorted(
                self.bubbles,
                key=lambda b: (int(b.bubble_data.y / 20), b.bubble_data.x),
            )

            # 2. Баблы без текста — распознать через PaddleOCR при наличии изображения и OCR
            if self.image_path and os.path.isfile(self.image_path) and self.ocr_service:
                print("[Paste Redakt] OCR: filling empty bubbles from image")
                full_img = cv2.imread(self.image_path)
                if full_img is not None:
                    for b in sorted_bubbles:
                        if self._is_cancelled:
                            return
                        t = str(b.bubble_data.text_content or "").strip()
                        if not t:
                            x, y, w, h = b.bubble_data.x, b.bubble_data.y, b.bubble_data.w, b.bubble_data.h
                            x1 = max(0, x)
                            y1 = max(0, y)
                            x2 = min(full_img.shape[1], x + w)
                            y2 = min(full_img.shape[0], y + h)
                            if x2 > x1 and y2 > y1:
                                crop = full_img[y1:y2, x1:x2]
                                try:
                                    result = self.ocr_service.recognize(crop)
                                    if result and result.text:
                                        b.bubble_data.text_content = str(result.text).strip()
                                except Exception:
                                    pass

            # Доступные строки редакта (без used; строки с * в начале учитываем, в промпт подаём без *)
            def redakt_line_text(item: dict) -> str:
                return (item.get("text") or "").strip()

            available = []
            for i, item in enumerate(self.redakt_manager.lines):
                if item.get("used", False):
                    continue
                text = redakt_line_text(item)
                if not text:
                    continue
                if text.isdigit() and len(text) < 4:
                    continue
                available.append({"orig_index": i, "text": text})

            total_bubbles = len(sorted_bubbles)
            self.progress.emit(0, total_bubbles, "Matching with AI (Perplexity)...")
            matched_count = 0
            redakt_start = 0
            i = 0
            from utils.perplexity_client import ask_perplexity

            chunk_index = 0
            while i < len(sorted_bubbles) and not self._is_cancelled:
                chunk = sorted_bubbles[i : i + REDAKT_CHUNK_BUBBLES]
                n_bubbles = len(chunk)
                need_redakt = n_bubbles + REDAKT_EXTRA_LINES
                redakt_slice = available[redakt_start : redakt_start + need_redakt]
                if not redakt_slice:
                    break

                chunk_index += 1
                # Промпт: баблы (OCR) и строки редакта — именно это подаём нейросети
                bubble_texts = []
                for j, b in enumerate(chunk):
                    t = str(b.bubble_data.text_content or "").strip() or "(empty)"
                    bubble_texts.append(f"{j + 1}: {t}")
                redakt_texts = []
                for j, r in enumerate(redakt_slice):
                    # В промпт подаём без ведущего * (звуки/ремарки)
                    t = (r["text"].lstrip("*").strip() or r["text"])
                    redakt_texts.append(f"{j + 1}: {t}")

                if not bubble_texts or not redakt_texts:
                    print("[Paste Redakt] SKIP chunk %d: empty bubbles (%d) or redakt (%d)" % (
                        chunk_index, len(bubble_texts), len(redakt_texts)))
                    i += n_bubbles
                    continue

                prompt = _build_match_prompt(bubble_texts, redakt_texts)
                self.progress.emit(i, total_bubbles, f"Perplexity: chunk {chunk_index}...")
                print("[Paste Redakt] Perplexity: sending chunk %d (%d bubbles, %d redakt lines), prompt len=%d..." % (
                    chunk_index, n_bubbles, len(redakt_texts), len(prompt)))
                response = ask_perplexity(prompt, timeout_seconds=90)
                print("[Paste Redakt] Perplexity: chunk %d response received (%d chars)" % (chunk_index, len(response or "")))
                if response:
                    print("[Paste Redakt] response preview: %r" % (response[:200] if len(response) > 200 else response))
                if self._is_cancelled:
                    return

                # Парсим ответ: строки вида "bubble_index\tredakt_index" или "bubble_index\tunrecognized_text"
                mapping = _parse_match_response(response, n_bubbles)
                print("[Paste Redakt] chunk %d parsed mapping: %d entries, %s" % (chunk_index, len(mapping), list(mapping.items())[:5]))
                last_redakt_idx = -1
                for local_idx, redakt_idx in mapping.items():
                    if redakt_idx is None:
                        continue
                    if redakt_idx == "unrecognized_text":
                        continue
                    try:
                        ri = int(redakt_idx)
                        if 1 <= ri <= len(redakt_slice):
                            bubble = chunk[local_idx]
                            line_data = redakt_slice[ri - 1]
                            bubble.bubble_data.text_content = line_data["text"]
                            bubble.bubble_data.text_validated = True
                            orig = line_data["orig_index"]
                            self.redakt_manager.lines[orig]["used"] = True
                            self.redakt_manager.lines[orig]["matched_bubble_id"] = bubble.bubble_data.id
                            matched_count += 1
                            last_redakt_idx = max(last_redakt_idx, ri)
                    except (ValueError, TypeError, IndexError):
                        pass

                if last_redakt_idx >= 0:
                    redakt_start += last_redakt_idx
                else:
                    redakt_start += max(1, n_bubbles)
                redakt_start = min(redakt_start, len(available))
                i += n_bubbles
                self.progress.emit(i, total_bubbles, f"Matched {matched_count}...")

            msg = f"Matched {matched_count} bubbles."
            print("[Paste Redakt] worker finished: %s" % msg)
            result = {
                "success": True,
                "message": msg,
                "matched_count": matched_count,
                "diff": len(available) - total_bubbles,
            }
            self.finished.emit(result)

        except Exception as e:
            print("[Paste Redakt] worker error: %s" % e)
            if not self._is_cancelled:
                self.error.emit(str(e))
                import traceback
                traceback.print_exc()

    def cancel(self):
        self._is_cancelled = True


class RedaktMatchWorkerVector(QThread):
    """
    Сопоставление редакта с баблами через мультиязычное векторное сравнение (эмбеддинги).
    Логика: баблы и строки редакта без знаков ?!. при сравнении; баблы/строки только из ?!. не трогаем.
    Подробный дебаг в консоль и в debug_redakt_vector.json.
    """
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(int, int, str)

    def __init__(
        self,
        redakt_manager,
        bubbles: list,
        validation_engine=None,
    ):
        super().__init__()
        self.redakt_manager = redakt_manager
        self.bubbles = bubbles
        self.validation_engine = validation_engine
        self._is_cancelled = False

    def run(self):
        try:
            print("[Paste Redakt Vector] RedaktMatchWorkerVector.run() started")
            if self._is_cancelled:
                return
            if not self.redakt_manager.lines:
                self.error.emit("No redakt loaded")
                return
            if not self.bubbles:
                self.error.emit("No bubbles to paste redakt to")
                return

            engine = getattr(self.validation_engine, "validator", None) if self.validation_engine else None
            if engine is None or getattr(engine, "model", None) is None:
                print("[Paste Redakt Vector] DEBUG: sentence_transformers not available, abort")
                self.error.emit(
                    "Vector matching requires sentence-transformers and the model paraphrase-multilingual-mpnet-base-v2.\n\n"
                    "Install: pip install sentence-transformers"
                )
                return

            sorted_bubbles = sorted(
                self.bubbles,
                key=lambda b: (int(b.bubble_data.y / 20), b.bubble_data.x),
            )
            total_bubbles = len(sorted_bubbles)
            self.progress.emit(0, total_bubbles, "Vector: preparing...")

            # Баблы для сравнения: только не «только пунктуация»
            bubbles_data = []
            for b in sorted_bubbles:
                t = str(b.bubble_data.text_content or "").strip()
                if _is_only_punctuation(t):
                    print("[Paste Redakt Vector] DEBUG: skip bubble (only punctuation) id=%s text=%r" % (getattr(b.bubble_data, "id", ""), t[:50]))
                    continue
                ocr_norm = _normalize_for_compare(t)
                bubbles_data.append({"id": b.bubble_data.id, "ocr": ocr_norm or "(empty)"})

            if not bubbles_data:
                print("[Paste Redakt Vector] DEBUG: no bubbles to match (all skipped as only punctuation)")
                self.finished.emit({"success": True, "message": "No bubbles to match (all only punctuation).", "matched_count": 0, "diff": 0})
                return

            n_bubbles = len(bubbles_data)
            need_redakt = n_bubbles + REDAKT_EXTRA_LINES

            # Строки редакта — чанк как в Paste Redakt (AI): N баблов + 5 строк от текущей позиции (не passed, не used)
            available = []
            for i, item in enumerate(self.redakt_manager.lines):
                if item.get("passed", False) or item.get("used", False):
                    continue
                text = (item.get("text") or "").strip()
                if not text:
                    continue
                if text.isdigit() and len(text) < 4:
                    continue
                norm = _normalize_for_compare(text)
                available.append({"orig_index": i, "text": text, "normalized": norm})
                if len(available) >= need_redakt:
                    break

            if not available:
                print("[Paste Redakt Vector] DEBUG: no redakt lines to match (chunk empty or all passed/used)")
                self.finished.emit({"success": True, "message": "No redakt lines to match.", "matched_count": 0, "diff": 0})
                return

            redakt_lines = [{"text": r["normalized"], "index": r["orig_index"]} for r in available]
            print("[Paste Redakt Vector] DEBUG: bubbles_to_match=%d redakt_pool=%d" % (len(bubbles_data), len(redakt_lines)))
            self.progress.emit(0, total_bubbles, "Vector: aligning...")

            matches = engine.align_sequences(bubbles_data, redakt_lines)

            debug_log = {
                "bubbles_to_match": len(bubbles_data),
                "redakt_pool": len(redakt_lines),
                "matches_count": len(matches),
                "matches": [{"bubble_id": m["bubble_id"], "redakt_index": m["redakt_index"], "score": m.get("score")} for m in matches],
            }

            matched_count = 0
            bubble_id_to_wrapper = {b.bubble_data.id: b for b in sorted_bubbles}
            for m in matches:
                if self._is_cancelled:
                    return
                bubble_id = m["bubble_id"]
                redakt_index = m["redakt_index"]
                score = m.get("score", 0)
                b = bubble_id_to_wrapper.get(bubble_id)
                if b is None:
                    print("[Paste Redakt Vector] DEBUG: match bubble_id=%s not found in list" % bubble_id)
                    continue
                if redakt_index < 0 or redakt_index >= len(self.redakt_manager.lines):
                    print("[Paste Redakt Vector] DEBUG: match redakt_index=%d out of range" % redakt_index)
                    continue
                line_data = self.redakt_manager.lines[redakt_index]
                b.bubble_data.text_content = line_data["text"]
                b.bubble_data.text_validated = True
                line_data["used"] = True
                line_data["matched_bubble_id"] = bubble_id
                matched_count += 1
                print("[Paste Redakt Vector] DEBUG: matched bubble_id=%s -> redakt_index=%d score=%.4f" % (bubble_id, redakt_index, score))

            try:
                import json
                project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                debug_path = os.path.join(project_root, "debug_redakt_vector.json")
                with open(debug_path, "w", encoding="utf-8") as f:
                    json.dump(debug_log, f, ensure_ascii=False, indent=2)
                print("[Paste Redakt Vector] DEBUG: wrote %s" % debug_path)
            except Exception as e:
                print("[Paste Redakt Vector] DEBUG: failed to write debug file: %s" % e)

            msg = "Matched %d bubbles (vector)." % matched_count
            print("[Paste Redakt Vector] worker finished: %s" % msg)
            self.finished.emit({
                "success": True,
                "message": msg,
                "matched_count": matched_count,
                "diff": len(available) - total_bubbles,
            })
        except Exception as e:
            print("[Paste Redakt Vector] worker error: %s" % e)
            if not self._is_cancelled:
                self.error.emit(str(e))
            import traceback
            traceback.print_exc()

    def cancel(self):
        self._is_cancelled = True


def _build_match_prompt(bubble_lines: List[str], redakt_lines: List[str]) -> str:
    """Промпт без \\n: page.type() отправляет Enter на каждом \\n, поэтому один запрос — одна строка. Разделитель | """
    sep = " | "
    return (
        "BUBBLES (OCR in order): " + sep.join(bubble_lines)
        + " REDAKT LINES (in order): " + sep.join(redakt_lines)
        + " TASK: Match each bubble to one redakt line by reading order. Output ONLY mapping lines, one per bubble. Format: bubble_index TAB redakt_index (1-based) or bubble_index TAB unrecognized_text. OUTPUT:"
    )


def _parse_match_response(response: str, expected_bubbles: int) -> dict:
    """Парсит ответ нейросети: строки 'idx TAB val' или 'idx val'. Возвращает {local_bubble_index_0based: redakt_index_or_unrecognized_text}."""
    result = {}
    if not response:
        return result
    text = response.strip().replace("\\n", "\n").replace("\r", "")
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^(\d+)[\t\s]+(.+)$", line)
        if not m:
            continue
        left, rest = m.group(1), (m.group(2) or "").strip()
        if not left.isdigit():
            continue
        val = rest.split()[0] if rest else ""
        try:
            bubble_idx = int(left)
            val_lower = (val or "").lower()
            if val_lower == "unrecognized_text":
                result[bubble_idx - 1] = "unrecognized_text"
            elif val.isdigit():
                result[bubble_idx - 1] = int(val)
            else:
                result[bubble_idx - 1] = rest
        except (ValueError, TypeError):
            continue
    return result
