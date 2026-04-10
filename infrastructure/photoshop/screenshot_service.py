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

    def get_active_document_preview(self, max_size: int = 800) -> Optional[str]:
        """
        Generates a fast preview of the active document.
        - Duplicates document (in memory)
        - Resizes to max_size
        - Saves to temp JPG
        - Returns path to temp file
        
        Args:
            max_size: Maximum width/height in pixels
            
        Returns:
            Path to temporary JPG preview file or None
        """
        if not self._connection.is_connected or self._connection.get_document_count() == 0:
            return None
            
        import tempfile
        # Create a temp file path (we will let PS create it)
        temp_dir = tempfile.gettempdir().replace("\\", "/")
        temp_name = "ps_fast_preview.jpg"
        temp_path = f"{temp_dir}/{temp_name}"
        
        script = f"""
        (function() {{
            try {{
                var doc = app.activeDocument;
                // Duplicate to avoid messing with original
                var dup = doc.duplicate("preview_dup");
                
                try {{
                    // Flatten to reduce size/complexity
                    dup.flatten();
                    
                    // Resize to thumbnail size
                    var ratio = 1;
                    var w = dup.width.as("px");
                    var h = dup.height.as("px");
                    if (w > {max_size} || h > {max_size}) {{
                        if (w > h) {{
                            ratio = {max_size} / w;
                        }} else {{
                            ratio = {max_size} / h;
                        }}
                        dup.resizeImage(UnitValue(w * ratio, "px"), null, null, ResampleMethod.BICUBIC);
                    }}
                    
                    // Save context
                    var file = new File("{temp_path}");
                    var jpgOpts = new JPEGSaveOptions();
                    jpgOpts.quality = 5; // Low quality for speed
                    
                    dup.saveAs(file, jpgOpts, true);
                    dup.close(SaveOptions.DONOTSAVECHANGES);
                    
                    return "{temp_path}";
                    
                }} catch(e) {{
                    dup.close(SaveOptions.DONOTSAVECHANGES);
                    return "error: " + e.message;
                }}
            }} catch(e) {{
                return "error: " + e.message;
            }}
        }})();
        """
        
        try:
            result = self._connection.execute_jsx(script)
            if result and str(result).startswith("error"):
                print(f"[Screenshot] Preview error: {result}")
                return None
            
            # Check if file exists
            if result and os.path.exists(result):
                return result
            
            # Sometimes PS returns path with different slash convention
            if os.path.exists(temp_path):
                return temp_path
                
        except Exception as e:
            print(f"[Screenshot] Preview failed: {e}")
            
        return None
