import sys
import os

# Добавляем корень проекта в PATH
project_root = r"c:\Users\1\PycharmProjects\ManhwaHelperUI"
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.types_struct import BubbleData
from application.services.text_form_service import run_form_for_bubbles
from infrastructure.photoshop.photoshop_client_adapter import PhotoshopClientAdapter
from utils.text_presets import PresetManager

def main():
    print("--- ТЕСТ ЦЕНТРИРОВАНИЯ ---")
    
    # 1. Данные баббла
    text = "Но ты ведь понимаешь, что этого не добиться лишь словами, да?"
    b = BubbleData(
        id=777, 
        x=300, y=300, w=600, h=600, 
        class_id=0, 
        class_name='speech', 
        detected_shape='oval', 
        text_content=text, 
        font_family="Arial",
        text_color="#000000"
    )

    # 2. Менеджер пресетов
    pm = PresetManager()
    if not pm.presets:
        preset_name = "Default"
    else:
        preset_name = list(pm.presets.keys())[0]
    
    print(f"Используем пресет: {preset_name}")

    # 3. Запуск формовки (ТЕПЕРЬ ВЫЗЫВАЕТ calculate_auto_centering ВНУТРИ)
    print("Запуск формовки...")
    processed, debug_log = run_form_for_bubbles([b], pm, preset_name, dpi=72.0)
    
    if b.auto_centered_coords:
        print(f"Формовка успешно завершена. Размер шрифта: {b.computed_font_size}")
        print(f"Координаты авто-центровки: {b.auto_centered_coords}")
    else:
        print(f"Ошибка: Координаты центровки не рассчитаны! (processed={processed})")
        return

    # 4. Экспорт в Photoshop
    print("Подключение к Photoshop...")
    bridge = PhotoshopClientAdapter()
    if bridge.connect():
        try:
            print("Создаем новый документ в Photoshop...")
            # Используем _connection вместо _conn
            bridge._connection.execute_jsx("app.documents.add(1200, 1200, 72, 'Centering Test', NewDocumentMode.RGB);")
        except Exception as e:
            print(f"Предупреждение при создании документа: {e}")

        print("Экспорт текстового слоя...")
        preset_obj = pm.get_preset(preset_name)
        style = preset_obj.get_style_merged('speech')
        style.font_name = "ArialMT"
        
        bridge.create_text_layer(b, style)
        print("ГОТОВО! Проверьте Photoshop.")
    else:
        print("ОШИБКА: Не удалось подключиться к Photoshop.")

if __name__ == "__main__":
    main()
