import os
import cv2
import numpy as np
from PIL import Image
from copy import deepcopy
from UI.dialogs import NestedValidationDialog
from utils.dataset_utils import get_dataset_saver

class ConflictResolver:
    def resolve(self, bubbles, image_path, parent_widget):
        """
        Ищет пересекающиеся баблы и вызывает диалог.
        Загружает кусочки изображения (crop) по требованию, чтобы не забить память.
        """
        print("[Resolver] resolve() STARTED", flush=True)
        if not bubbles: return []

        # Сортируем: сначала крупные
        bubbles.sort(key=lambda b: b.w * b.h, reverse=True)

        keep = []
        discarded_indices = set()

        # Ленивая загрузка Pillow (откроем, только если найдем конфликт)
        pil_img = None

        try:
            for i in range(len(bubbles)):
                if i in discarded_indices: continue

                parent = bubbles[i]
                conflicts = [parent]
                conflict_indices = [i]

                # Ищем вложенных детей
                for j in range(i + 1, len(bubbles)):
                    if j in discarded_indices: continue
                    child = bubbles[j]

                    x1 = max(parent.x, child.x)
                    y1 = max(parent.y, child.y)
                    x2 = min(parent.x + parent.w, child.x + child.w)
                    y2 = min(parent.y + parent.h, child.y + child.h)
                    inter = max(0, x2 - x1) * max(0, y2 - y1)
                    child_area = child.w * child.h

                    if child_area > 0 and (inter / child_area) > 0.8:
                        conflicts.append(child)
                        conflict_indices.append(j)

                if len(conflicts) > 1:
                    print(f"[Resolver] Conflict detected: {len(conflicts)} bubbles. Preparing dialog...", flush=True)

                    # 1. Открываем файл (один раз)
                    if pil_img is None and image_path and os.path.exists(image_path):
                        pil_img = Image.open(image_path)

                    if pil_img:
                        # 2. Вычисляем общую рамку конфликта
                        min_x = min(c.x for c in conflicts)
                        min_y = min(c.y for c in conflicts)
                        max_x = max(c.x + c.w for c in conflicts)
                        max_y = max(c.y + c.h for c in conflicts)

                        # Добавим небольшие отступы
                        margin = 20
                        min_x = max(0, min_x - margin)
                        min_y = max(0, min_y - margin)
                        max_x = min(pil_img.width, max_x + margin)
                        max_y = min(pil_img.height, max_y + margin)

                        # 3. Вырезаем (Crop) - это быстро и мало весит
                        crop = pil_img.crop((min_x, min_y, max_x, max_y))
                        conflict_img_np = cv2.cvtColor(np.array(crop), cv2.COLOR_RGB2BGR)

                        # 4. Создаем копии бабблов со сдвинутыми координатами (локальными для кропа)
                        local_conflicts = []
                        for c in conflicts:
                            lc = deepcopy(c)
                            lc.x -= min_x
                            lc.y -= min_y
                            local_conflicts.append(lc)

                        # 5. Показываем диалог
                        dlg = NestedValidationDialog(conflict_img_np, local_conflicts, parent_widget)
                        if dlg.exec():
                            result = dlg.get_result()
                            
                            # Проверяем результат
                            if isinstance(result, list) and len(result) == 0:
                                # НОВАЯ ЛОГИКА: Пользователь выбрал "Оба верны, оставить"
                                print(f"[Resolver] User chose to keep all {len(conflicts)} conflicting bubbles")
                                for c in conflicts:
                                    keep.append(c)
                                # Все конфликты помечаем как обработанные
                                for idx in conflict_indices:
                                    discarded_indices.add(idx)
                                    
                            elif result:
                                # Выбрана одна детекция
                                winner = next((c for c in conflicts if c.id == result.id), parent)
                                keep.append(winner)
                                
                                # Все участники конфликта помечаются как обработанные
                                for idx in conflict_indices:
                                    discarded_indices.add(idx)
                                
                                # Сохраняем отклоненные детекции в dataset_updates
                                rejected = [c for c in conflicts if c.id != winner.id]
                                if rejected and image_path and os.path.exists(image_path):
                                    try:
                                        # Загружаем полное изображение для кропов
                                        full_img = cv2.imread(image_path)
                                        if full_img is not None:
                                            saver = get_dataset_saver()
                                            orig_name = os.path.splitext(os.path.basename(image_path))[0]
                                            saved_count = saver.save_conflict_rejected(full_img, rejected, orig_name)
                                            print(f"[Resolver] Saved {saved_count} rejected detections to dataset")
                                    except Exception as e:
                                        print(f"[Resolver] Failed to save rejected detections: {e}")
                            else:
                                # Отмена диалога -> оставляем родителя
                                keep.append(parent)
                        else:
                            keep.append(parent)
                    else:
                        # Если картинку не удалось открыть, просто оставляем самого большого
                        keep.append(parent)
                        for idx in conflict_indices: discarded_indices.add(idx)
                else:
                    keep.append(parent)

        except Exception as e:
            print(f"[Error] Conflict resolution failed: {e}", flush=True)
            import traceback
            traceback.print_exc()
            return bubbles  # В случае сбоя возвращаем всё как есть

        return keep

