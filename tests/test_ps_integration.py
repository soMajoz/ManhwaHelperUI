# -*- coding: utf-8 -*-
import os
import sys

# Добавляем путь к проекту
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_ps_integration():
    print("=" * 60)
    print("ТЕСТ ИНТЕГРАЦИИ С PHOTOSHOP")
    print("=" * 60)
    
    # 1. Импорты
    print("\n[1/4] Проверка зависимостей...")
    try:
        import win32com.client
        print("  ✓ win32com")
    except:
        print("  ✗ win32com - установите: pip install pywin32")
        return False
    
    try:
        from PIL import Image
        print("  ✓ Pillow")
    except:
        print("  ✗ Pillow - установите: pip install Pillow")
        return False
    
    # 2. Подключение
    print("\n[2/4] Подключение к Photoshop...")
    try:
        from utils.ps_bridge import PhotoshopClient
        ps = PhotoshopClient()
        
        if not ps.app:
            print("  ✗ Не удалось подключиться")
            print("  Убедитесь что Photoshop запущен!")
            return False
        
        print(f"  ✓ Подключено через: {ps.connection_method}")
    except Exception as e:
        print(f"  ✗ Ошибка: {e}")
        return False
    
    # 3. Проверка документа
    print("\n[3/4] Проверка документа...")
    try:
        doc_info = ps.get_document_info()
        
        if not doc_info["exists"]:
            print("  ⚠ Нет открытых документов")
            print("  Откройте изображение в Photoshop для полного теста")
            return True
        
        print(f"  ✓ Документ открыт: {doc_info['name']}")
        print(f"    - Сохранен: {doc_info['has_path']}")
        print(f"    - Временный: {doc_info.get('is_temp', False)}")
        
        if doc_info.get("has_path"):
            print(f"    - Путь: {doc_info['path']}")
        
    except Exception as e:
        print(f"  ✗ Ошибка: {e}")
        return False
    
    # 4. Тест сохранения
    print("\n[4/4] Тест экспорта...")
    test_path = os.path.join(os.getcwd(), "test_export.png")
    
    try:
        result = ps.save_temp_view(test_path)
        
        if result and os.path.exists(result):
            print(f"  ✓ Экспорт успешен: {result}")
            
            # Проверка
            img = Image.open(result)
            file_size = os.path.getsize(result)
            
            print(f"    - Размер: {file_size} bytes")
            print(f"    - Разрешение: {img.size}")
            print(f"    - Режим: {img.mode}")
            
            return True
        else:
            print(f"  ✗ Экспорт не удался")
            return False
            
    except Exception as e:
        print(f"  ✗ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("\n🔧 Тест новой функциональности автосохранения\n")
    
    success = test_ps_integration()
    
    print("\n" + "=" * 60)
    if success:
        print("✓ ВСЕ ТЕСТЫ ПРОЙДЕНЫ!")
        print("\nТеперь можно:")
        print("1. Перетащить изображение из RAR в Photoshop")
        print("2. Запустить SCAN PS")
        print("3. Подтвердить автосохранение")
        print("4. Наслаждаться работающим сканированием!")
    else:
        print("✗ ТЕСТЫ НЕ ПРОЙДЕНЫ")
        print("\nПроверьте:")
        print("- Photoshop запущен?")
        print("- Документ открыт?")
        print("- Все зависимости установлены?")
    print("=" * 60)
    
    input("\nНажмите Enter для выхода...")
