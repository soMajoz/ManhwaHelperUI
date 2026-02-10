# -*- coding: utf-8 -*-
"""
Photoshop Screenshot Service
Отдельная ответственность: сохранение скриншотов
Принцип: Single Responsibility
"""

import os
from typing import Optional
from .connection_manager import PhotoshopConnectionManager


class ScreenshotService:
    """
    Сервис для сохранения скриншотов из Photoshop.
    Только screenshot логика, без других операций.
    """
    
    def __init__(self, connection: PhotoshopConnectionManager):
        """
        Args:
            connection: Менеджер подключения к Photoshop
        """
        self._connection = connection
    
    def save_screenshot(self, output_path: str, compression: int = 9) -> Optional[str]:
        """
        Сохранить скриншот активного документа
        
        Args:
            output_path: Путь для сохранения PNG
            compression: Уровень сжатия (0-9, где 9 = максимальное)
            
        Returns:
            Путь к сохраненному файлу или None при ошибке
        """
        if not self._connection.is_connected:
            print("[Screenshot] Not connected to Photoshop")
            return None
        
        if self._connection.get_document_count() == 0:
            print("[Screenshot] No documents open")
            return None
        
        # Нормализуем путь для JSX
        clean_path = os.path.abspath(output_path).replace("\\", "/")
        
        # Генерируем JSX скрипт для сохранения
        jsx_script = self._generate_save_jsx(clean_path, compression)
        
        try:
            self._connection.execute_jsx(jsx_script)
            
            # Проверяем что файл создан
            if os.path.exists(output_path):
                file_size = os.path.getsize(output_path)
                print(f"[Screenshot] Saved: {output_path} ({file_size / 1024:.1f} KB)")
                return output_path
            else:
                print("[Screenshot] File not created")
                return None
                
        except Exception as e:
            print(f"[Screenshot] Error: {e}")
            return None
    
    def _generate_save_jsx(self, path: str, compression: int) -> str:
        """
        Генерирует JSX скрипт для сохранения PNG
        
        Args:
            path: Путь для сохранения (Unix style)
            compression: Уровень сжатия (0-9)
            
        Returns:
            JSX код
        """
        return f"""
(function() {{
    try {{
        var doc = app.activeDocument;
        var file = new File("{path}");
        
        // PNG Save Options (максимальное сжатие)
        var pngOpts = new PNGSaveOptions();
        pngOpts.compression = {compression};  // 0-9, где 9 = максимальное сжатие
        pngOpts.interlaced = false;
        
        doc.saveAs(file, pngOpts, true);
        
        // Success marker
        return "saved";
    }} catch(e) {{
        return "error: " + e.message;
    }}
}})();
        """.strip()
    
    def get_document_resolution(self) -> float:
        """
        Получить DPI/resolution активного документа
        
        Returns:
            DPI документа (по умолчанию 72.0)
        """
        if not self._connection.is_connected:
            return 72.0
        
        try:
            jsx = """
            (function() {
                var doc = app.activeDocument;
                return doc.resolution;
            })();
            """
            result = self._connection.execute_jsx(jsx)
            return float(result) if result else 72.0
        except:
            return 72.0
