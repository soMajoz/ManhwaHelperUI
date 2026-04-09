import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional

class CharacterMerger:
    """
    Объединяет детектированные буквы в слова
    """

    def __init__(self, space_threshold_multiplier: float = 0.55, expansion_px: int = 5):
        """
        Args:
            space_threshold_multiplier: Множитель для определения пробела
            expansion_px: Количество пикселей для расширения итоговой рамки слова (padding)
        """
        self.space_threshold_multiplier = space_threshold_multiplier
        self.expansion_px = expansion_px

    def merge_characters(self, detections: List[Dict]) -> List[Dict]:
        """
        Объединить буквы в слова

        Args:
            detections: Список детекций букв с координатами

        Returns:
            Список объединенных слов (боксов)
        """
        if not detections:
            return []

        # Вычисляем медианную ширину символа, игнорируя мелкий шум (< 10px)
        widths = [d['w'] for d in detections]
        valid_widths = [w for w in widths if w > 10]
        if valid_widths:
            avg_char_width = np.median(valid_widths)
        else:
            avg_char_width = np.median(widths) if widths else 10.0

        space_threshold = avg_char_width * self.space_threshold_multiplier

        # print(f"[Merger] Avg char width: {avg_char_width:.1f}px, space threshold: {space_threshold:.1f}px")

        # 0. Предварительно объединяем ВЕРТИКАЛЬНЫЕ фрагменты (части иероглифов)
        # Если два бокса имеют сильное горизонтальное перекрытие и находятся близко по Y - это один символ
        detections = self._merge_vertical_fragments(detections)

        # Сортируем детекции по строкам (Y), затем по позиции в строке (X)
        sorted_dets = sorted(detections, key=lambda d: (d['y'], d['x']))

        # Группируем по строкам (близкие по Y)
        lines = []
        current_line = [sorted_dets[0]]

        for det in sorted_dets[1:]:
            # Проверяем вертикальное перекрытие с ЛЮБОЙ буквой в текущей строке
            # (а не только с последней - важно для наслоенных букв!)
            has_overlap = False

            for line_char in current_line:
                y_overlap = self._calc_vertical_overlap(line_char, det)

                # Если перекрытие > 30% высоты - это та же строка
                if y_overlap > 0.3:
                    has_overlap = True
                    break

            if has_overlap:
                current_line.append(det)
            else:
                # Новая строка
                lines.append(current_line)
                current_line = [det]

        if current_line:
            lines.append(current_line)

        # print(f"[Merger] Found {len(lines)} text lines")

        # Объединяем буквы в слова для каждой строки
        merged_words = []

        for line_idx, line in enumerate(lines):
            # Сортируем буквы в строке слева направо
            line = sorted(line, key=lambda d: d['x'])

            current_word = [line[0]]

            for char in line[1:]:
                # Проверяем связь с ЛЮБОЙ буквой в текущем слове (не только с последней!)
                should_merge = False

                for word_char in current_word:
                    # Проверяем горизонтальное перекрытие (для наслоенных букв)
                    h_overlap = self._calc_horizontal_overlap(word_char, char)

                    # Если буквы наслаиваются по горизонтали > 10% - точно одно слово
                    if h_overlap > 0.1:
                        should_merge = True
                        break

                    # Расстояние между буквами (горизонтальное)
                    # От конца word_char до начала char
                    # Расстояние между буквами (горизонтальное)
                    # От конца word_char до начала char
                    distance = char['x'] - (word_char['x'] + word_char['w'])
                    
                    # Если расстояние меньше порога - это одно слово
                    if distance < space_threshold:
                        should_merge = True
                        break
                        should_merge = True
                        break

                if should_merge:
                    current_word.append(char)
                else:
                    # Пробел! Сохраняем текущее слово и начинаем новое
                    merged_words.append(self._merge_chars_to_bbox(current_word, line_idx))
                    current_word = [char]

            # Сохраняем последнее слово в строке
            if current_word:
                merged_words.append(self._merge_chars_to_bbox(current_word, line_idx))

        # print(f"[Merger] Merged {len(detections)} characters into {len(merged_words)} words")

        return merged_words

    def _merge_vertical_fragments(self, detections: List[Dict]) -> List[Dict]:
        """
        Предварительное объединение вертикальных фрагментов (частей одного символа).
        Полезно для иероглифов, где верхняя и нижняя части могут детектироваться отдельно.
        """
        if not detections:
            return []

        # Сортируем по Y
        dets = sorted(detections, key=lambda d: d['y'])
        merged = []
        skip_indices = set()

        for i, d1 in enumerate(dets):
            if i in skip_indices:
                continue

            current_det = d1.copy()
            
            # Ищем кандидатов на объединение СНИЗУ
            # (так как мы идем сверху вниз)
            for j, d2 in enumerate(dets[i+1:], start=i+1):
                if j in skip_indices:
                    continue

                # Сильное вертикальное удаление - дальше искать нет смысла
                # (предполагаем, что фрагменты рядом)
                if d2['y'] > current_det['y'] + current_det['h'] + current_det['h'] * 1.5:
                     break
                
                # Проверка горизонтального перекрытия
                x1_1, x2_1 = current_det['x'], current_det['x'] + current_det['w']
                x1_2, x2_2 = d2['x'], d2['x'] + d2['w']
                
                overlap_x1 = max(x1_1, x1_2)
                overlap_x2 = min(x2_1, x2_2)
                overlap_w = max(0, overlap_x2 - overlap_x1)
                
                min_w = min(current_det['w'], d2['w'])
                
                # Если перекрытие по ширине > 60% от меньшей ширины (было 0.5)
                horizontal_overlap_ratio = overlap_w / min_w if min_w > 0 else 0
                
                if horizontal_overlap_ratio > 0.6:
                    # Проверка вертикальной близости
                    # Разрыв между низом первого и верхом второго
                    y1_bottom = current_det['y'] + current_det['h']
                    dist_y = d2['y'] - y1_bottom
                    
                    min_h = min(current_det['h'], d2['h'])
                    
                    # Если фрагмент мелкий (часть буквы), разрешаем больший разрыв (до 8px)
                    # Если крупный (строка), только минимальный (3px или 10% от высоты)
                    if min_h < 15:
                         max_dist = max(6, min_h * 0.5)
                    else:
                         max_dist = max(3, min_h * 0.1)
                    
                    # Если dist_y < 0 - это перекрытие, что отлично
                    if dist_y < max_dist:
                        # ОБЪЕДИНЯЕМ!
                        # Расширяем current_det
                        new_y = min(current_det['y'], d2['y'])
                        new_x = min(current_det['x'], d2['x'])
                        new_max_x = max(current_det['x'] + current_det['w'], d2['x'] + d2['w'])
                        new_max_y = max(current_det['y'] + current_det['h'], d2['y'] + d2['h'])
                        
                        current_det['x'] = new_x
                        current_det['y'] = new_y
                        current_det['w'] = new_max_x - new_x
                        current_det['h'] = new_max_y - new_y
                        
                        # Обновляем confidence (среднее или макс?) берем среднее
                        current_det['confidence'] = (current_det['confidence'] + d2['confidence']) / 2
                        
                        # Если есть маски - тоже надо бы объединить, но тут пока без масок на этом этапе
                        # Если ключа yolo_mask нет, то и ладно. Если есть - надо мержить
                        if 'yolo_mask' in current_det and 'yolo_mask' in d2:
                             # Просто логическое ИЛИ, если размеры совпадают (они должны быть на весь имидж)
                             # Тут предполагается что маски одного размера (размера картинки/бабла)
                             try:
                                 current_det['yolo_mask'] = cv2.bitwise_or(current_det['yolo_mask'], d2['yolo_mask'])
                             except:
                                 pass
                        
                        skip_indices.add(j)
                        # Продолжаем поиск для этого же current_det (вдруг там 3 части)
            
            merged.append(current_det)

        return merged

    def _calc_vertical_overlap(self, box1: Dict, box2: Dict) -> float:
        """Вычислить вертикальное перекрытие двух боксов (0-1)"""
        y1_min = box1['y']
        y1_max = box1['y'] + box1['h']
        y2_min = box2['y']
        y2_max = box2['y'] + box2['h']

        overlap_start = max(y1_min, y2_min)
        overlap_end = min(y1_max, y2_max)
        overlap_height = max(0, overlap_end - overlap_start)

        min_height = min(box1['h'], box2['h'])

        return overlap_height / min_height if min_height > 0 else 0

    def _calc_horizontal_overlap(self, box1: Dict, box2: Dict) -> float:
        """Вычислить горизонтальное перекрытие двух боксов (0-1)"""
        x1_min = box1['x']
        x1_max = box1['x'] + box1['w']
        x2_min = box2['x']
        x2_max = box2['x'] + box2['w']

        overlap_start = max(x1_min, x2_min)
        overlap_end = min(x1_max, x2_max)
        overlap_width = max(0, overlap_end - overlap_start)

        min_width = min(box1['w'], box2['w'])

        return overlap_width / min_width if min_width > 0 else 0

    def _merge_chars_to_bbox(self, chars: List[Dict], line_idx: int) -> Optional[Dict]:
        """Объединить список букв в один bbox с поддержкой наклона"""
        if not chars:
            return None

        # Находим границы объединенного бокса
        min_x = min(c['x'] for c in chars)
        min_y = min(c['y'] for c in chars)
        max_x = max(c['x'] + c['w'] for c in chars)
        max_y = max(c['y'] + c['h'] for c in chars)

        # Расширяем рамку (padding)
        # Координаты могут стать < 0, это нормально, при обрезке (crop) они будут ограничены
        min_x = max(0, min_x - self.expansion_px)
        min_y = max(0, min_y - self.expansion_px)
        max_x += self.expansion_px
        max_y += self.expansion_px

        # Усредняем confidence
        avg_conf = np.mean([c['confidence'] for c in chars])

        # Вычисляем rotated bbox для всего слова на основе углов обычных bbox букв
        rotated_box = None
        angle = 0.0

        # Собираем все углы обычных bbox букв
        all_points = []
        for char in chars:
            # 4 угла обычного bbox
            x, y, w, h = char['x'], char['y'], char['w'], char['h']
            all_points.append([x, y])
            all_points.append([x + w, y])
            all_points.append([x + w, y + h])
            all_points.append([x, y + h])

        # Для большинства случаев (горизонтальный/вертикальный текст)
        # minAreaRect дает "кривые" боксы на шуме или пунктуации (вылеты).
        # Поэтому используем обычный AABB, но в формате повернутого бокса для совместимости.
        # Если нужна реальная поддержка наклонного текста, нужно использовать OBB модель.
        
        # 4 точки AABB: TL, TR, BR, BL
        rotated_box = [
            [min_x, min_y],
            [max_x, min_y],
            [max_x, max_y],
            [min_x, max_y]
        ]
        angle = 0.0

        return {
            'x': min_x,
            'y': min_y,
            'w': max_x - min_x,
            'h': max_y - min_y,
            'confidence': avg_conf,
            'num_chars': len(chars),
            'line_idx': line_idx,
            'rotated_box': rotated_box,  # Повернутый bbox для слова
            'angle': angle,  # Угол наклона слова
            'chars': chars  # Список букв, входящих в слово (для объединения масок)
        }
