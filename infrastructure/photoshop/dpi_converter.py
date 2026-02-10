# -*- coding: utf-8 -*-
"""
DPI Converter для Photoshop
Отдельная ответственность: конвертация размеров для разных DPI
Принцип: Single Responsibility - только DPI конвертация
"""


class DPIConverter:
    """
    Утилита для конвертации размеров между пикселями и points с учетом DPI.
    Photoshop работает с points (pt), где 72 DPI = 1:1 с пикселями.
    """
    
    PHOTOSHOP_BASE_DPI = 72.0
    
    @staticmethod
    def pixels_to_points(pixels: float, dpi: float) -> float:
        """
        Конвертировать пиксели в points с учетом DPI документа
        
        Args:
            pixels: Размер в пикселях
            dpi: DPI документа (resolution)
            
        Returns:
            Размер в points для Photoshop
            
        Example:
            # Документ 144 DPI, размер 100px
            >>> DPIConverter.pixels_to_points(100, 144)
            50.0  # В Photoshop это будет 50pt
        """
        if dpi <= 0:
            return pixels
        
        ratio = DPIConverter.PHOTOSHOP_BASE_DPI / dpi
        return pixels * ratio
    
    @staticmethod
    def points_to_pixels(points: float, dpi: float) -> float:
        """
        Конвертировать points обратно в пиксели
        
        Args:
            points: Размер в points (Photoshop)
            dpi: DPI документа
            
        Returns:
            Размер в пикселях
        """
        if dpi <= 0:
            return points
        
        ratio = dpi / DPIConverter.PHOTOSHOP_BASE_DPI
        return points * ratio
    
    @staticmethod
    def get_dpi_ratio(dpi: float) -> float:
        """
        Получить коэффициент конвертации для данного DPI
        
        Args:
            dpi: DPI документа
            
        Returns:
            Ratio для умножения (72/dpi)
        """
        if dpi <= 0:
            return 1.0
        return DPIConverter.PHOTOSHOP_BASE_DPI / dpi
    
    @staticmethod
    def convert_bubble_coordinates(
        x: int, y: int, w: int, h: int, 
        font_size: float, 
        dpi: float
    ) -> dict:
        """
        Конвертировать все координаты bubble для Photoshop
        
        Args:
            x, y, w, h: Координаты в пикселях
            font_size: Размер шрифта в конфиге (всегда для 72 PPI — «Старый размер»)
            dpi: DPI текущего документа Photoshop («Новый PPI»)
            
        Returns:
            Словарь с конвертированными значениями в points
            
        Note:
            - Координаты: pixels * (72/dpi) → points.
            - Шрифт по формуле: Новый размер = Старый размер × (Новый PPI / Старый PPI),
              т.е. font_size_pt = font_size * (dpi / 72).
            - Пример: 30 × 350/72 ≈ 146.
        """
        coord_ratio = DPIConverter.get_dpi_ratio(dpi)
        font_scale_ratio = dpi / DPIConverter.PHOTOSHOP_BASE_DPI if dpi > 0 else 1.0
        
        return {
            'x': x * coord_ratio,
            'y': y * coord_ratio,
            'w': w * coord_ratio,
            'h': h * coord_ratio,
            'font_size': font_size * font_scale_ratio,
            'ratio': coord_ratio  # Для stroke/glow/gradient sizes
        }
