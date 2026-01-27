import os

class RedaktManager:
    def __init__(self):
        self.lines = []
        self.file_path = None

    def clear(self):
        """Очистить редакт из памяти"""
        self.lines = []
        self.file_path = None

    def load_file(self, path: str) -> tuple[bool, str, int]:
        """
        Загружает файл редакта.
        Returns: (success, message, lines_count)
        """
        if not path:
            return False, "No path provided", 0

        try:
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
                    'matched_bubble_id': None
                })

            self.file_path = path
            return True, f"Loaded {len(self.lines)} lines", len(self.lines)

        except Exception as e:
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
                import docx
                doc = docx.Document(path)
                for para in doc.paragraphs:
                    # ВАЖНО: Параграф может содержать переносы строк!
                    if para.text:
                        # Разбиваем параграф на строки
                        split_lines = para.text.split('\n')
                        raw_lines.extend(split_lines)
            except ImportError:
                raise ImportError("Библиотека 'python-docx' не установлена.\nНе могу открыть .docx")
            except Exception as e:
                raise Exception(f"Ошибка чтения DOCX: {e}")
        else:
            # TXT Fallback
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    raw_lines = f.readlines()
            except UnicodeDecodeError:
                # Попытка CP1251 если UTF-8 не сработал
                with open(path, 'r', encoding='cp1251') as f:
                    raw_lines = f.readlines()

        # Финальная очистка
        clean_lines = []
        for line in raw_lines:
            # Убираем пробелы по краям
            text = line.strip()
            # Пропускаем пустые строки
            if not text:
                continue
            clean_lines.append(text)

        return clean_lines

