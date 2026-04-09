import os
import re
import math
import argparse
from pathlib import Path
from datetime import datetime

try:
    from PIL import Image
    import imagehash
    HAS_IMAGEHASH = True
except ImportError:
    HAS_IMAGEHASH = False

def parse_filename(filename):
    """Парсит имя файла и возвращает время и координаты: crop_HH-MM-SS_xX_yY.jpg"""
    match = re.match(r'crop_(\d{2}-\d{2}-\d{2})_x(\d+)_y(\d+)\.jpg$', filename)
    if match:
        time_str, x_str, y_str = match.groups()
        x, y = int(x_str), int(y_str)
        time_obj = datetime.strptime(time_str, "%H-%M-%S")
        return time_obj, x, y
    return None

def group_by_coords(files_info, tolerance=10):
    """
    Группирует файлы, если их координаты отличаются не более чем на tolerance.
    files_info - список кортежей: (filepath, time_obj, x, y)
    """
    groups = []
    for info in files_info:
        filepath, time_obj, x, y = info
        placed = False
        for group in groups:
            # Сравниваем с первым элементом в группе (центром кластера)
            ref_x, ref_y = group[0][2], group[0][3]
            distance = math.hypot(x - ref_x, y - ref_y)
            if distance <= tolerance:
                group.append(info)
                placed = True
                break
        if not placed:
            groups.append([info])
    return groups

def deduplicate_folder(folder_path, tolerance=10, use_hash=False, hash_threshold=8, keep='newest', dry_run=True):
    folder = Path(folder_path)
    jpg_files = list(folder.glob('crop_*.jpg'))
    
    files_info = []
    for jpg in jpg_files:
        parsed = parse_filename(jpg.name)
        if parsed:
            time_obj, x, y = parsed
            files_info.append((jpg, time_obj, x, y))
            
    # шаг 1: Быстрая группировка по координатам
    coord_groups = group_by_coords(files_info, tolerance=tolerance)
    
    removed_count = 0
    kept_count = 0
    
    for group in coord_groups:
        if len(group) == 1:
            kept_count += 1
            continue
            
        # шаг 2: Опциональная детальная проверка по perceptual hash
        subgroups = []
        if use_hash and HAS_IMAGEHASH:
            for info in group:
                jpg_path = info[0]
                try:
                    img = Image.open(jpg_path)
                    phash = imagehash.phash(img)
                except Exception as e:
                    print(f"[!] Ошибка чтения файла {jpg_path.name}: {e}")
                    subgroups.append([info])
                    continue
                    
                placed = False
                for subgroup in subgroups:
                    ref_hash = subgroup[0][4] # Хэш первого файла в подгруппе
                    # Обычное вычитание хэшей в imagehash дает Hamming-расстояние
                    if phash - ref_hash <= hash_threshold:
                        subgroup.append(info + (phash,))
                        placed = True
                        break
                if not placed:
                    subgroups.append([info + (phash,)])
            
            # Возвращаем к формату без хэша для дальнейшей работы
            final_groups = [[item[:4] for item in sg] for sg in subgroups]
        else:
            final_groups = [group]
            
        # шаг 3: Обработка дубликатов и удаление
        for f_group in final_groups:
            if len(f_group) == 1:
                kept_count += 1
                continue
                
            # Сортируем по времени (time_obj)
            f_group.sort(key=lambda item: item[1])
            
            if keep == 'newest':
                files_to_remove = f_group[:-1] # Оставляем последний (самый новый)
                kept_file = f_group[-1]
            else: # oldest
                files_to_remove = f_group[1:] # Оставляем первый (самый старый)
                kept_file = f_group[0]
                
            kept_count += 1
            
            coords_str = f"x={kept_file[2]}, y={kept_file[3]}"
            print(f"\n[ГРУППА] Найдено {len(f_group)} дублей около ({coords_str}) в папке {folder.name}:")
            print(f"  ✓ Оставляем: {kept_file[0].name}")
            
            for f_info in files_to_remove:
                jpg_path = f_info[0]
                txt_path = jpg_path.with_suffix('.txt')
                
                if dry_run:
                    print(f"  ✗ [DRY RUN] Будет удалено: {jpg_path.name} (и .txt)")
                    removed_count += 1
                else:
                    print(f"  ✗ Удаление: {jpg_path.name} (и .txt)")
                    try:
                        jpg_path.unlink() # удаляем картинку
                        removed_count += 1
                        if txt_path.exists():
                            txt_path.unlink() # удаляем txt
                    except Exception as e:
                        print(f"    [!] Ошибка при удалении: {e}")
                    
    return removed_count, kept_count

def main():
    parser = argparse.ArgumentParser(description="Скрипт для поиска и удаления дублирующихся датасетов (кропов).")
    parser.add_argument("--path", type=str, default="dataset_updates", help="Путь к корню dataset_updates")
    parser.add_argument("--tolerance", type=int, default=15, help="Допустимая погрешность координат (пиксели)")
    parser.add_argument("--use-hash", action="store_true", help="Дополнительно проверять через perceptual hash (комбо-режим)")
    parser.add_argument("--hash-threshold", type=int, default=8, help="Порог для pHash: отличие <= N считается дублем")
    parser.add_argument("--keep", choices=['newest', 'oldest'], default='newest', help="Какую копию оставлять")
    parser.add_argument("--execute", action="store_true", help="Выполнить РЕАЛЬНОЕ УДАЛЕНИЕ (без этого флага скрипт просто покажет, что будет удалено)")
    
    args = parser.parse_args()
    
    target_path = Path(args.path)
    if not target_path.exists() or not target_path.is_dir():
        print(f"Ошибка: Директория {target_path.absolute()} не найдена!")
        return
        
    if args.use_hash and not HAS_IMAGEHASH:
        print("ВНИМАНИЕ: Запрошен режим --use-hash, но библиотека imagehash не установлена.")
        print("Установите её через: pip install imagehash")
        print("Скрипт продолжит работу только по координатам.\n")
        args.use_hash = False

    dry_run = not args.execute
    if dry_run:
        print("="*60)
        print("🔄 ЗАПУСК В РЕЖИМЕ DRY-RUN (ТЕСТОВЫЙ РЕЖИМ)")
        print("Файлы не будут удалены. Чтобы удалить, запустите с флагом --execute")
        print("="*60)

    total_removed = 0
    total_kept = 0
    
    # Рекурсивно перебираем все папки внутри dataset_updates
    for root, dirs, files in os.walk(target_path):
        # Проверяем, есть ли тут crop_*.jpg
        if any(f.startswith('crop_') and f.endswith('.jpg') for f in files):
            removed, kept = deduplicate_folder(
                folder_path=root,
                tolerance=args.tolerance,
                use_hash=args.use_hash,
                hash_threshold=args.hash_threshold,
                keep=args.keep,
                dry_run=dry_run
            )
            total_removed += removed
            total_kept += kept
            
    print("\n" + "="*60)
    if dry_run:
        print(f"📊 ИТОГИ (DRY RUN): Будет удалено {total_removed} файлов. Останется уникальных: {total_kept}")
    else:
        print(f"📊 ИТОГИ: Успешно удалено {total_removed} файлов. Уникальных сохранено: {total_kept}")
        
    if dry_run and total_removed > 0:
        print("\nДля применения удаления запустите:")
        hash_flag = " --use-hash" if args.use_hash else ""
        print(f"python deduplicate_dataset.py --execute{hash_flag}")

if __name__ == "__main__":
    main()
