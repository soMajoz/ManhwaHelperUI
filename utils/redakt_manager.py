import os

class RedaktManager:
    def __init__(self):
        self.lines = []
        self.file_path = None

    def clear(self):
        """Очистить редакт из памяти"""
        self.lines = []
        self.file_path = None

    def mark_used_as_passed(self) -> None:
        """Пометить как «пройденные» все строки до последней использованной (включая её). Новая страница / Scan PS."""
        last_used_index = -1
        for i, item in enumerate(self.lines):
            if item.get('used', False) and item.get('matched_bubble_id') is not None:
                last_used_index = i
        if last_used_index >= 0:
            for j in range(0, last_used_index + 1):
                self.lines[j]['passed'] = True
                # Clear session-specific matching state to avoid ID overlap with new bubbles on next page
                self.lines[j]['used'] = False
                self.lines[j]['matched_bubble_id'] = None

    def _empty_line_dict(self, text: str = ""):
        return {
            'text': text,
            'used': False,
            'matched_bubble_id': None,
            'passed': False,
        }

    def insert_line(self, index: int, text: str = "") -> None:
        """Вставить строку редакта по индексу (0 = сверху)."""
        line = self._empty_line_dict(text)
        self.lines.insert(index, line)

    def add_line_top(self, text: str = "") -> None:
        """Добавить пустую строку сверху."""
        self.insert_line(0, text)

    def add_line_bottom(self, text: str = "") -> None:
        """Добавить пустую строку внизу."""
        self.lines.append(self._empty_line_dict(text))

    def set_line_text(self, index: int, text: str) -> None:
        """Изменить текст строки по индексу."""
        if 0 <= index < len(self.lines):
            self.lines[index]['text'] = text

    def set_line_passed(self, index: int, passed: bool) -> None:
        """Пометить строку как «пройденную» (красная в UI) или снять пометку."""
        if 0 <= index < len(self.lines):
            self.lines[index]['passed'] = bool(passed)

    def apply_pass_filters(self, filter_strings: list) -> int:
        """
        Пометить красным (passed=True) строки, текст которых точно совпадает
        с одной из строк в filter_strings (сравнение: strip + lower).
        Строки не удаляются. Возвращает количество помеченных.
        """
        if not filter_strings:
            return 0
        match_set = {s.strip().lower() for s in filter_strings if s and str(s).strip()}
        if not match_set:
            return 0
        count = 0
        for item in self.lines:
            t = (item.get("text") or "").strip().lower()
            if t in match_set:
                item["passed"] = True
                count += 1
        return count

    def remove_line(self, index: int) -> None:
        """Удалить строку по индексу."""
        if 0 <= index < len(self.lines):
            self.lines.pop(index)

    def load_file(self, path: str) -> tuple[bool, str, int]:
        """
        Загружает файл редакта.
        Returns: (success, message, lines_count)
        """
        if not path:
            return False, "No path provided", 0

        try:
            # Проверка существования файла
            if not os.path.exists(path):
                return False, f"File not found: {path}", 0
            
            # Проверка размера файла (защита от слишком больших файлов)
            file_size = os.path.getsize(path)
            max_size = 10 * 1024 * 1024  # 10 MB
            if file_size > max_size:
                return False, f"File too large: {file_size / 1024 / 1024:.1f} MB (max: 10 MB)", 0
            
            print(f"[RedaktManager] File size: {file_size / 1024:.1f} KB")
            
            # Очищаем старые данные перед загрузкой
            self.clear()
            
            raw_lines = self._parse_file(path)
            if not raw_lines:
                return False, "File is empty or could not be parsed", 0

            # Структура хранения: текст + статус использования
            self.lines = []
            for line in raw_lines:
                text = line.strip()
                if not text: continue

                self.lines.append({
                    'text': text,
                    'used': False,
                    'matched_bubble_id': None,
                    'passed': False,  # True после смены страницы / Scan PS — строка «пройдена»
                })

            self.file_path = path
            print(f"[RedaktManager] ✓ Successfully loaded {len(self.lines)} lines")
            return True, f"Loaded {len(self.lines)} lines", len(self.lines)

        except ImportError as e:
            print(f"[RedaktManager] ✗ ImportError: {e}")
            return False, str(e), 0
        except Exception as e:
            print(f"[RedaktManager] ✗ Exception: {e}")
            import traceback
            traceback.print_exc()
            return False, str(e), 0

    def sync_with_bubbles(self, bubbles) -> tuple[bool, str, int, int]:
        """
        СТРОГАЯ ПОСЛЕДОВАТЕЛЬНАЯ СИНХРОНИЗАЦИЯ (STRICT SEQUENTIAL)
        Returns: (success, message, matched_count, diff)
        """
        if not self.lines:
            return False, "Сначала загрузите файл редакта!", 0, 0

        if not bubbles:
            return False, "Нет баблов для синхронизации", 0, 0

        # 1. Сортировка бабблов (сверху-вниз, слева-направо)
        # Допуск 20px по Y группирует баблы в одну "строку"
        sorted_bubbles = sorted(
            bubbles,
            key=lambda b: (int(b.bubble_data.y / 20), b.bubble_data.x)
        )

        # 2. Формируем очередь доступных строк (Queue)
        script_queue = []
        for i, item in enumerate(self.lines):
            # Если строка уже использована (например, вручную), пропускаем
            if item.get('used', False):
                continue

            text = item['text'].strip()

            # --- ФИЛЬТРЫ ---
            # 1. Игнорируем звуки (начинаются с *)
            if text.startswith('*'):
                continue

            # 2. Игнорируем служебные пометки (например "Страница 21")
            # Если строка содержит только цифры и короче 4 символов
            if text.isdigit() and len(text) < 4:
                continue

            # Добавляем в очередь
            script_queue.append({'orig_index': i, 'text': text})

        # 3. Строгое присваивание (Zipper)
        matches_count = 0
        limit = min(len(sorted_bubbles), len(script_queue))

        for i in range(limit):
            bubble = sorted_bubbles[i]
            line_data = script_queue[i]

            # Сохраняем старый OCR текст в заметки (бэкап)
            if not bubble.bubble_data.notes:
                bubble.bubble_data.notes = f"OCR: {bubble.bubble_data.text_content}"

            # ПРИСВАИВАЕМ ТЕКСТ
            bubble.bubble_data.text_content = line_data['text']
            bubble.bubble_data.text_validated = True

            # Помечаем строку в общем списке как использованную
            orig_idx = line_data['orig_index']
            self.lines[orig_idx]['used'] = True
            self.lines[orig_idx]['matched_bubble_id'] = bubble.bubble_data.id

            matches_count += 1

        # 4. Анализ результатов
        diff = len(script_queue) - len(sorted_bubbles)
        msg = f"Успешно заполнено: {matches_count} баблов."

        if diff > 0:
            msg += f"\n\nВнимание: В редакте осталось {diff} лишних строк (не влезли)."
            msg += "\nВозможно, нейросеть пропустила несколько баблов."
        elif diff < 0:
            msg += f"\n\nВнимание: На картинке осталось {abs(diff)} пустых баблов."
            msg += "\nВ редакте не хватило строк (или они были отфильтрованы как звуки)."

        return True, msg, matches_count, diff

    def _parse_file(self, path: str) -> list:
        """Читает DOCX или TXT и возвращает список ЧИСТЫХ строк"""
        ext = os.path.splitext(path)[1].lower()
        raw_lines = []

        if ext == ".docx":
            try:
                print(f"[RedaktManager] Attempting to load .docx file: {path}")
                
                # Check if python-docx is available
                try:
                    import docx
                    print(f"[RedaktManager] python-docx imported successfully")
                except ImportError as e:
                    print(f"[RedaktManager] ✗ python-docx not installed")
                    raise ImportError("Библиотека 'python-docx' не установлена.\n\nУстановите командой:\npip install python-docx")
                
                # Load document with safety checks
                try:
                    doc = docx.Document(path)
                except Exception as e:
                    print(f"[RedaktManager] ✗ Failed to open document: {e}")
                    raise Exception(f"Не удалось открыть .docx файл:\n{e}\n\nВозможно файл поврежден или защищен паролем.")
                
                # Check if document is valid
                if not hasattr(doc, 'paragraphs'):
                    raise Exception("Документ не содержит параграфов (возможно поврежден)")
                
                para_count = len(doc.paragraphs)
                print(f"[RedaktManager] Document loaded, paragraphs: {para_count}")
                
                # Limit paragraph count for safety
                if para_count > 10000:
                    raise Exception(f"Документ слишком большой: {para_count} параграфов (макс: 10000)")
                
                # Extract text safely
                for i, para in enumerate(doc.paragraphs):
                    try:
                        # Check if paragraph has text attribute
                        if not hasattr(para, 'text'):
                            continue
                        
                        para_text = para.text
                        if not para_text:
                            continue
                        
                        # Limit line length for safety
                        if len(para_text) > 10000:
                            print(f"[RedaktManager] ⚠ Paragraph {i} too long ({len(para_text)} chars), truncating")
                            para_text = para_text[:10000]
                        
                        # Разбиваем параграф на строки
                        split_lines = para_text.split('\n')
                        raw_lines.extend(split_lines)
                        
                    except Exception as e:
                        print(f"[RedaktManager] ⚠ Error processing paragraph {i}: {e}")
                        continue
                
                print(f"[RedaktManager] Extracted {len(raw_lines)} raw lines from .docx")
                
                if not raw_lines:
                    raise Exception("Документ не содержит текста")
                
            except ImportError as e:
                raise
            except Exception as e:
                print(f"[RedaktManager] ✗ Error reading DOCX: {e}")
                import traceback
                traceback.print_exc()
                raise
        else:
            # TXT Fallback
            print(f"[RedaktManager] Loading .txt file: {path}")
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    raw_lines = f.readlines()
                print(f"[RedaktManager] Loaded {len(raw_lines)} lines (UTF-8)")
            except UnicodeDecodeError:
                print(f"[RedaktManager] UTF-8 failed, trying CP1251...")
                # Попытка CP1251 если UTF-8 не сработал
                with open(path, 'r', encoding='cp1251') as f:
                    raw_lines = f.readlines()
                print(f"[RedaktManager] Loaded {len(raw_lines)} lines (CP1251)")
            except Exception as e:
                print(f"[RedaktManager] ✗ Error reading TXT: {e}")
                raise Exception(f"Ошибка чтения TXT: {e}")

        # Финальная очистка
        clean_lines = []
        for line in raw_lines:
            # Убираем пробелы по краям
            text = line.strip()
            # Пропускаем пустые строки
            if not text:
                continue
            clean_lines.append(text)

        print(f"[RedaktManager] Final clean lines: {len(clean_lines)}")
        return clean_lines

