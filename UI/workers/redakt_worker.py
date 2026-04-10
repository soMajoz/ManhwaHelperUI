# -*- coding: utf-8 -*-
"""
Redakt Workers - Фоновая загрузка и сопоставление редакта через векторное сравнение.
"""

import os
from typing import Optional
from PyQt6.QtCore import QThread, pyqtSignal, QMutex, QMutexLocker
from utils.cv_utils import to_int_coord
from utils.debug_log import debug_log




# Знаки препинания, убираемые при векторном сравнении (сильно влияют на эмбеддинги)
PUNCT_FOR_COMPARE = "?!.,;:"
REDAKT_EXTRA_LINES = 5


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


class RedaktMatchWorkerVector(QThread):
    """
    Сопоставление редакта с баблами через мультиязычное векторное сравнение (эмбеддинги).
    Логика: баблы и строки редакта без знаков ?!. при сравнении; баблы/строки только из ?!. не трогаем.
    Подробный дебаг в консоль и в debug_redakt_vector.json.
    """
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(int, int, str)
    match_done_batch = pyqtSignal(object)  # list of (bubble_id, text)

    def __init__(
        self,
        redakt_manager,
        bubbles: list,
        validation_engine=None,
        validation_mutex: Optional[QMutex] = None,
    ):
        super().__init__()
        self.redakt_manager = redakt_manager
        self.validation_engine = validation_engine
        self.validation_mutex = validation_mutex


        
        # Snapshot bubbles data for thread safety
        self._bubble_snapshots = []
        for b in bubbles:
            bd = b.bubble_data
            self._bubble_snapshots.append({
                'id': bd.id,
                'x': to_int_coord(bd.x),
                'y': to_int_coord(bd.y),
                'text_content': bd.text_content,
                'original_text': bd.original_text
            })

            
        self.validation_engine = validation_engine
        self._is_cancelled = False


    def run(self):
        try:
            print("[Paste Redakt Vector] RedaktMatchWorkerVector.run() started")
            debug_log("RedaktMatchVector", f"run() started, snapshots={len(self._bubble_snapshots)}")
            
            # Файловый логгер: держим отдельное имя, чтобы не конфликтовать с локальными переменными
            try:
                from utils.debug_log import debug_log as file_debug_log
            except Exception:
                file_debug_log = None
            if file_debug_log is not None:
                file_debug_log("RedaktMatchVector", "worker started")
            if self._is_cancelled:
                return
            if not self.redakt_manager.lines:
                debug_log("RedaktMatchVector", "ABORT: redakt_manager.lines is empty")
                self.error.emit("No redakt loaded")
                return
            if not self._bubble_snapshots:
                debug_log("RedaktMatchVector", "ABORT: _bubble_snapshots is empty (no bubbles selected)")
                self.error.emit("No bubbles to paste redakt to")
                return


            engine = getattr(self.validation_engine, "validator", None) if self.validation_engine else None
            if engine is None or getattr(engine, "model", None) is None:
                print("[Paste Redakt Vector] DEBUG: sentence_transformers not available, abort")
                debug_log("RedaktMatchVector", "ABORT: sentence_transformers not available")
                self.error.emit(
                    "Vector matching requires sentence-transformers and the model paraphrase-multilingual-mpnet-base-v2.\n\n"
                    "Install: pip install sentence-transformers"
                )
                return

            sorted_snapshots = sorted(
                self._bubble_snapshots,
                key=lambda b: (int(b['y'] / 20), b['x']),
            )
            total_bubbles = len(sorted_snapshots)
            self.progress.emit(0, total_bubbles, "Vector: preparing...")
            if file_debug_log is not None:
                try:
                    file_debug_log("RedaktMatchVector", f"sorted_bubbles={total_bubbles}")
                except Exception:
                    pass

            # Баблы для сравнения: только не «только пунктуация»
            bubbles_data = []
            for b in sorted_snapshots:
                # Use original_text if available (raw OCR), else text_content
                raw_text = b['original_text'] if b['original_text'] is not None else b['text_content']
                t = str(raw_text or "").strip()
                if _is_only_punctuation(t):
                    print("[Paste Redakt Vector] DEBUG: skip bubble (only punctuation) id=%s text=%r" % (b['id'], t[:50]))
                    if file_debug_log is not None:
                        try:
                            file_debug_log(
                                "RedaktMatchVector",
                                f"skip_only_punct id={b['id']} text={t[:80]}"
                            )
                        except Exception:
                            pass
                    continue
                ocr_norm = _normalize_for_compare(t)
                bubbles_data.append({"id": b['id'], "ocr": ocr_norm or "(empty)"})


            if not bubbles_data:
                print("[Paste Redakt Vector] DEBUG: no bubbles to match (all skipped as only punctuation)")
                debug_log("RedaktMatchVector", "ABORT: no bubbles to match (all punctuation skipped)")
                if file_debug_log is not None:
                    file_debug_log("RedaktMatchVector", "no_bubbles_to_match_only_punct")
                self.finished.emit({"success": True, "message": "No bubbles to match (all only punctuation).", "matched_count": 0, "diff": 0})
                return

            n_bubbles = len(bubbles_data)
            need_redakt = n_bubbles + REDAKT_EXTRA_LINES

            # Строки редакта — окно N баблов + 5 строк от текущей позиции (не passed, не used)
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
                debug_log("RedaktMatchVector", "ABORT: no redakt lines available (chunk empty)")
                print("[Paste Redakt Vector] DEBUG: no redakt lines to match (chunk empty or all passed/used)")
                if file_debug_log is not None:
                    file_debug_log("RedaktMatchVector", "no_redakt_lines_available")
                self.finished.emit({"success": True, "message": "No redakt lines to match.", "matched_count": 0, "diff": 0})
                return

            redakt_lines = [{"text": r["normalized"], "index": r["orig_index"]} for r in available]
            print("[Paste Redakt Vector] DEBUG: bubbles_to_match=%d redakt_pool=%d" % (len(bubbles_data), len(redakt_lines)))
            if file_debug_log is not None:
                try:
                    file_debug_log(
                        "RedaktMatchVector",
                        f"bubbles_to_match={len(bubbles_data)} redakt_pool={len(redakt_lines)}"
                    )
                except Exception:
                    pass
            self.progress.emit(0, total_bubbles, "Vector: aligning...")

            # Align sequences (через мьютекс, если есть)
            # The `engine` is `self.validation_engine.validator`.
            # The `align_sequences` method expects `bubble_texts_norm` and `redakt_texts_norm`
            # which are lists of strings.
            bubble_texts_norm = [b["ocr"] for b in bubbles_data]
            redakt_texts_norm = [r["text"] for r in redakt_lines]

            matches = []
            if self.validation_mutex:
                debug_log("RedaktMatchVector", f"Attempting wait for validation_mutex (bubbles={len(bubble_texts_norm)}, lines={len(redakt_texts_norm)})")
                while not self._is_cancelled:
                    if self.validation_mutex.tryLock(100):
                        debug_log("RedaktMatchVector", "Mutex LOCKED")
                        try:
                            # matches: list of (bubble_idx, redakt_line_idx)
                            debug_log("RedaktMatchVector", "Calling engine.align_sequences...")
                            matches = engine.align_sequences(
                                bubble_texts_norm, redakt_texts_norm, threshold=0.3
                            )
                            debug_log("RedaktMatchVector", f"engine.align_sequences DONE, matches={len(matches)}")
                        finally:
                            self.validation_mutex.unlock()
                            debug_log("RedaktMatchVector", "Mutex UNLOCKED")
                        break
            else:
                debug_log("RedaktMatchVector", "No mutex provided, calling align_sequences directly")
                matches = engine.align_sequences(
                    bubble_texts_norm, redakt_texts_norm, threshold=0.3
                )
                debug_log("RedaktMatchVector", f"align_sequences DONE, matches={len(matches)}")


            debug_payload = {
                "bubbles_to_match": len(bubbles_data),
                "redakt_pool": len(redakt_lines),
                "matches_count": len(matches),
                "matches": [],
            }

            matched_count = 0
            matched_results = []
            for m in matches:
                if self._is_cancelled:
                    return
                
                # m: {"bubble_idx": int, "line_idx": int, "score": float}
                b_idx = m["bubble_idx"]
                r_idx = m["line_idx"]
                score = m.get("score", 0)

                # Маппинг относительных индексов обратно в реальные ID и индексы редакта
                bubble_id = bubbles_data[b_idx]["id"]
                redakt_index = redakt_lines[r_idx]["index"]
                
                debug_payload["matches"].append({
                    "bubble_id": bubble_id, 
                    "redakt_index": redakt_index, 
                    "score": score
                })
                
                if redakt_index < 0 or redakt_index >= len(self.redakt_manager.lines):
                    print("[Paste Redakt Vector] DEBUG: match redakt_index=%d out of range" % redakt_index)
                    if file_debug_log is not None:
                        file_debug_log("RedaktMatchVector", f"match_redakt_index_out_of_range idx={redakt_index}")
                    continue
                
                line_data = self.redakt_manager.lines[redakt_index]
                # Add to batch results (bubble_id, text, redakt_index)
                matched_results.append((bubble_id, line_data["text"], redakt_index))
                matched_count += 1


                print("[Paste Redakt Vector] DEBUG: matched bubble_id=%s -> redakt_index=%d score=%.4f" % (bubble_id, redakt_index, score))
                if file_debug_log is not None:
                    try:
                        file_debug_log(
                            "RedaktMatchVector",
                            f"match bubble_id={bubble_id} redakt_index={redakt_index} score={score:.4f}"
                        )
                    except Exception:
                        pass
            
            # Emit batch update signal
            if matched_results and not self._is_cancelled:
                debug_log("RedaktMatchVector", f"Emitting match_done_batch with {len(matched_results)} matches")
                self.match_done_batch.emit(matched_results)
                debug_log("RedaktMatchVector", "Emission DONE")


            try:
                import json
                project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                debug_path = os.path.join(project_root, "debug_redakt_vector.json")
                with open(debug_path, "w", encoding="utf-8") as f:
                    json.dump(debug_payload, f, ensure_ascii=False, indent=2)
                print("[Paste Redakt Vector] DEBUG: wrote %s" % debug_path)
            except Exception as e:
                print("[Paste Redakt Vector] DEBUG: failed to write debug file: %s" % e)

            msg = "Matched %d bubbles (vector)." % matched_count
            debug_log("RedaktMatchVector", f"finished: {msg}")
            print("[Paste Redakt Vector] worker finished: %s" % msg)
            if file_debug_log is not None:
                file_debug_log("RedaktMatchVector", f"worker finished matched_count={matched_count}")
            self.finished.emit({
                "success": True,
                "message": msg,
                "matched_count": matched_count,
                "diff": len(available) - total_bubbles,
            })
        except Exception as e:
            print("[Paste Redakt Vector] worker error: %s" % e)
            debug_log("RedaktMatchVector", f"ERROR: {e}")
            if not self._is_cancelled:
                self.error.emit(str(e))
            import traceback
            traceback.print_exc()

    def cancel(self):
        self._is_cancelled = True
