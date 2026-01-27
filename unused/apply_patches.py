# -*- coding: utf-8 -*-
import os
import re

def patch_ps_bridge():
    """Добавляет новые методы в ps_bridge.py"""
    file_path = r"C:\Users\1\PycharmProjects\ManhwaHelperUI\utils\ps_bridge.py"
    
    # Читаем с правильной кодировкой
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Новые методы для вставки ПЕРЕД prepare_environment
    new_methods = '''
    def get_document_info(self) -> dict:
        """Получить информацию о текущем документе"""
        if not self.app:
            return {"exists": False}
        
        try:
            if self.connection_method == "photoshop-python-api":
                if not hasattr(self.app, 'documents') or len(self.app.documents) == 0:
                    return {"exists": False}
                doc = self.app.activeDocument
                has_path = hasattr(doc, 'fullName') and doc.fullName
                doc_name = doc.name if hasattr(doc, 'name') else "Unknown"
                doc_path = str(doc.fullName) if has_path else None
            else:
                if self.app.Documents.Count == 0:
                    return {"exists": False}
                doc = self.app.ActiveDocument
                has_path = hasattr(doc, 'FullName') and doc.FullName
                doc_name = doc.Name
                doc_path = str(doc.FullName) if has_path else None
            
            # Проверка на временный файл
            is_temp = False
            if doc_path:
                import tempfile
                doc_path_lower = doc_path.lower()
                is_temp = (
                    '\\\\temp\\\\' in doc_path_lower or 
                    '\\\\tmp\\\\' in doc_path_lower or
                    'rar$' in doc_path_lower or
                    doc_path.startswith(tempfile.gettempdir())
                )
            
            return {
                "exists": True,
                "name": doc_name,
                "path": doc_path,
                "has_path": bool(doc_path),
                "is_temp": is_temp
            }
            
        except Exception as e:
            print(f"[ERROR] get_document_info failed: {e}")
            return {"exists": False}
    
    def auto_save_if_needed(self) -> Optional[str]:
        """Автоматически сохраняет документ если он из temp или не сохранен"""
        doc_info = self.get_document_info()
        
        if not doc_info["exists"]:
            print("[ERROR] No document open")
            return None
        
        print(f"[PS] Document info:")
        print(f"  - Name: {doc_info['name']}")
        print(f"  - Has path: {doc_info['has_path']}")
        print(f"  - Is temp: {doc_info.get('is_temp', False)}")
        
        # Если документ сохранен и не из temp - все ОК
        if doc_info["has_path"] and not doc_info.get("is_temp", False):
            print(f"[PS] Document already saved: {doc_info['path']}")
            return doc_info["path"]
        
        # Нужно сохранить
        print("[PS] Document needs to be saved (temp or unsaved)")
        
        # Создаем постоянную директорию
        import time
        import re
        save_dir = os.path.join(os.path.expanduser("~"), "Documents", "ManhwaHelper_Temp")
        os.makedirs(save_dir, exist_ok=True)
        
        # Генерируем имя файла
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        base_name = doc_info['name'].replace('.', '_')
        base_name = re.sub(r'[<>:"/\\\\|?*]', '_', base_name)
        
        save_path = os.path.join(save_dir, f"{base_name}_{timestamp}.psd")
        
        print(f"[PS] Auto-saving to: {save_path}")
        
        # Сохраняем через JSX
        jsx_path = save_path.replace("\\\\", "/")
        
        jsx_save = f"""
        (function() {{{{
            try {{{{
                var doc = app.activeDocument;
                var file = new File("{jsx_path}");
                
                if (!file.parent.exists) {{{{
                    file.parent.create();
                }}}}
                
                var opts = new PhotoshopSaveOptions();
                opts.embedColorProfile = true;
                opts.alphaChannels = true;
                opts.layers = true;
                
                doc.saveAs(file, opts, false, Extension.LOWERCASE);
                
                return "SUCCESS: " + file.fsName;
            }}}} catch(e) {{{{
                return "ERROR: " + e.toString();
            }}}}
        }})();
        """
        
        try:
            if hasattr(self.app, 'doJavaScript'):
                result = self.app.doJavaScript(jsx_save)
            else:
                result = self.app.DoJavaScript(jsx_save)
            
            print(f"[PS] Save result: {result}")
            
            if "ERROR" in str(result):
                print(f"[ERROR] Could not save document: {result}")
                return None
            
            if os.path.exists(save_path):
                print(f"[PS] ✓ Document saved successfully")
                return save_path
            else:
                print(f"[ERROR] File not created: {save_path}")
                return None
                
        except Exception as e:
            print(f"[ERROR] auto_save failed: {e}")
            import traceback
            traceback.print_exc()
            return None

'''
    
    # Добавляем импорт time и tempfile если их нет
    if 'import time' not in content:
        content = content.replace('import os', 'import os\nimport time\nimport tempfile\nimport re')
    
    # Ищем метод prepare_environment и вставляем ПЕРЕД ним
    pattern = r'(\n    def prepare_environment\(self\):)'
    if re.search(pattern, content):
        content = re.sub(pattern, new_methods + r'\1', content)
        print("✓ Новые методы добавлены")
    else:
        print("✗ Не найден метод prepare_environment")
        return False
    
    # Модифицируем save_temp_view
    old_save_temp = r'def save_temp_view\(self, temp_path: str\) -> Optional\[str\]:\s*"""[^"]*"""'
    new_save_temp = '''def save_temp_view(self, temp_path: str) -> Optional[str]:
        """
        Сохранить текущий вид Photoshop во временный файл PNG.
        УЛУЧШЕНО: с автоматическим сохранением temp документов
        """
        if not self.app:
            print("[ERROR] No Photoshop connection")
            return None
        
        try:
            # НОВОЕ: Проверяем и сохраняем документ если нужно
            print("[PS] Checking document status...")
            saved_doc_path = self.auto_save_if_needed()
            
            if not saved_doc_path:
                print("[WARNING] Could not ensure document is saved")
            
            # Продолжаем с экспортом
            if not hasattr(self.app, 'documents') or len(self.app.documents) == 0:
                return None'''
    
    content = re.sub(old_save_temp, new_save_temp, content, flags=re.DOTALL)
    print("✓ save_temp_view обновлен")
    
    # Сохраняем с правильной кодировкой
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"✓ Файл сохранен: {file_path}")
    return True

def patch_main_window():
    """Обновляет метод start_scan в main_window.py"""
    file_path = r"C:\Users\1\PycharmProjects\ManhwaHelperUI\UI\main_window.py"
    
    # Читаем с правильной кодировкой
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Ищем start_scan и добавляем проверку ПОСЛЕ инициализации детектора
    pattern = r'(self\.btn_scan\.setEnabled\(False\)\s+self\.statusBar\(\)\.showMessage\("Сканирование Photoshop\.\.\."\))'
    
    new_check = '''self.btn_scan.setEnabled(False)

        # НОВОЕ: Проверка документа
        from utils.ps_bridge import PhotoshopClient
        ps_check = PhotoshopClient()

        if not ps_check.app:
            self.btn_scan.setEnabled(True)
            QMessageBox.critical(
                self,
                "Ошибка подключения",
                "Не удалось подключиться к Photoshop!\\n\\n"
                "Убедитесь что Photoshop запущен."
            )
            return

        # Получаем информацию о документе
        doc_info = ps_check.get_document_info()

        if not doc_info["exists"]:
            self.btn_scan.setEnabled(True)
            QMessageBox.critical(
                self,
                "Нет документа",
                "В Photoshop нет открытых документов!\\n\\n"
                "Откройте изображение и повторите."
            )
            return

        # Проверка: Временный файл или не сохранен
        if not doc_info["has_path"] or doc_info.get("is_temp", False):
            reply = QMessageBox.warning(
                self,
                "⚠️ Документ из временной папки",
                f"Документ '{doc_info['name']}' открыт из архива или не сохранен!\\n\\n"
                "Для стабильной работы документ будет автоматически\\n"
                "сохранен в ~/Documents/ManhwaHelper_Temp/\\n\\n"
                "Это займет несколько секунд.\\n\\n"
                "Продолжить?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )

            if reply == QMessageBox.StandardButton.No:
                self.btn_scan.setEnabled(True)
                return

            self.statusBar().showMessage("Сохранение документа...", 0)

        self.statusBar().showMessage("Сканирование Photoshop...")'''
    
    if re.search(pattern, content):
        content = re.sub(pattern, new_check, content)
        print("✓ start_scan обновлен")
    else:
        print("✗ Не найден нужный паттерн в start_scan")
        return False
    
    # Сохраняем с правильной кодировкой
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"✓ Файл сохранен: {file_path}")
    return True

if __name__ == "__main__":
    print("=" * 60)
    print("ПРИМЕНЕНИЕ ИСПРАВЛЕНИЙ С СОХРАНЕНИЕМ КОДИРОВКИ")
    print("=" * 60)
    
    print("\n[1/2] Патчинг ps_bridge.py...")
    if patch_ps_bridge():
        print("✓ ps_bridge.py успешно обновлен")
    else:
        print("✗ Ошибка при обновлении ps_bridge.py")
    
    print("\n[2/2] Патчинг main_window.py...")
    if patch_main_window():
        print("✓ main_window.py успешно обновлен")
    else:
        print("✗ Ошибка при обновлении main_window.py")
    
    print("\n" + "=" * 60)
    print("ГОТОВО! Кодировка сохранена.")
    print("=" * 60)
    input("\nНажмите Enter...")
