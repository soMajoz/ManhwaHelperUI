from dataclasses import dataclass, field
import math
from typing import Optional, List, Dict, Any


def _bounded_style_px(value: Any, maximum: float) -> float:
    """Normalize model/UI effect sizes before they reach export code."""
    try:
        parsed = float(value or 0.0)
    except (TypeError, ValueError):
        parsed = 0.0
    if not math.isfinite(parsed):
        parsed = 0.0
    return max(0.0, min(float(maximum), parsed))


@dataclass
class BubbleData:
    """
    Основная структура для хранения данных о баббле (пузыре текста).
    Версия: Advanced Styles (Float Precision + Glow Spread + Gradient Angle)
    """

    # === БАЗОВАЯ ИНФОРМАЦИЯ ===
    id: int  # Уникальный идентификатор
    class_id: int  # ID класса (0-9)
    class_name: str  # Имя класса (speech, thought, etc)

    # === ГЕОМЕТРИЯ ===
    x: float  # X координата (пиксели)
    y: float  # Y координата (пиксели)
    w: float  # Ширина (пиксели)
    h: float  # Высота (пиксели)

    detected_shape: Optional[str] = None  # Auto-detected shape (rectangle, oval)
    outer_mask_polygon: Optional[List[List[float]]] = None  # Absolute outer bubble polygon
    text_safe_polygon: Optional[List[List[float]]] = None  # Absolute safe region for text
    mask_confidence: float = 0.0
    mask_status: str = "not_built"  # not_built / ok / fallback / failed
    mask_source: str = ""  # sam / geometry_fallback
    mask_centroid: Optional[Dict[str, float]] = None

    # === УВЕРЕННОСТЬ ДЕТЕКЦИИ ===
    confidence: float = 1.0  # 0.0-1.0 (от YOLO)

    # === ТЕКСТ И ВАЛИДАЦИЯ ===
    text_content: str = ""  # Распознанный или загруженный текст
    original_text: Optional[str] = None  # Оригинальный текст (OCR или ручной ввод) до применения Redakt/Form
    text_validated: bool = False  # Был ли текст валидирован через LLM
    font_family: str = "Arial"  # Семейство шрифта

    # === ОБНАРУЖЕННЫЕ СТИЛИ (High Precision) ===

    # Основной цвет текста
    text_color: str = "#000000"  # Hex-код

    # ОБВОДКА (Stroke)
    stroke_enabled: bool = False
    stroke_color: str = "#FFFFFF"
    stroke_width: float = 0.0  # Float для точности (OpenCV subpixel)
    stroke_opacity: float = 100.0  # 0.0 - 100.0

    # ВТОРАЯ ВНЕШНЯЯ ОБВОДКА (видимая ширина за первой обводкой)
    double_stroke_enabled: bool = False
    double_stroke_color: str = "#000000"
    double_stroke_width: float = 0.0
    double_stroke_opacity: float = 100.0

    # ВНЕШНЕЕ СВЕЧЕНИЕ (Glow/Halo)
    glow_enabled: bool = False
    glow_color: str = "#000000"
    glow_size: float = 0.0  # Размер (Blur Radius) в px
    glow_spread: float = 0.0  # Размах (Choke) в % (0-100)
    glow_opacity: float = 100.0  # Прозрачность

    # ГРАДИЕНТ (Gradient Overlay)
    gradient_enabled: bool = False
    gradient_color1: str = "#000000"  # Верхний/Левый цвет
    gradient_color2: str = "#FFFFFF"  # Нижний/Правый цвет
    gradient_angle: float = 90.0  # Угол (Float для точности)
    gradient_opacity: float = 100.0  # Прозрачность градиента
    gradient_blend_mode: str = "normal"  # Режим наложения
    gradient_reverse: bool = False  # Инверсия цветов
    gradient_align: bool = True  # Выравнивание по слою
    gradient_scale: float = 100.0  # Масштаб (процент)
    gradient_type: str = "linear"  # Тип: linear, radial, angle, reflected, diamond

    # === РЕЗУЛЬТАТЫ ФОРМОВКИ ===
    computed_font_size: Optional[float] = None  # Вычисленный размер шрифта (после автоподбора)
    computed_leading: Optional[float] = None  # Вычисленный интерлиньяж (в пунктах) для точного соответствия
    form_shape: str = ""  # Использованная форма (oval, rectangle, etc)
    form_lines_count: int = 0  # Количество строк после layout
    form_success: bool = False  # Успешно ли вписался текст
    
    # === AUTO-CENTERING (Collision-based) ===
    # Координаты, вычисленные инструментом центрирования (override manual)
    # Словарь {'y': int, 'h': int} или None
    auto_centered_coords: Optional[Dict[str, int]] = None
    
    # === TRANSIENT LAYOUT DATA (not serialized) ===
    # Cached placed_lines from run_form_for_bubbles for reuse by calculate_auto_centering
    _placed_lines: Optional[List[Any]] = field(default=None, repr=False)
    # Cached font metrics (ascender/descender in px) from shaping
    _layout_asc_px: float = 0.0
    _layout_desc_px: float = 0.0
    _layout_metric_asc_px: float = 0.0

    # === МЕТАИНФОРМАЦИЯ ===
    notes: str = ""  # Пользовательские заметки
    processed: bool = False  # Был ли обработан

    def __repr__(self) -> str:
        return (f"BubbleData(id={self.id}, class={self.class_name}, "
                f"pos=({self.x},{self.y}), size={self.w}x{self.h}, "
                f"text='{self.text_content[:15]}...', "
                f"stroke={self.stroke_enabled}({self.stroke_width:.1f}px), "
                f"grad={self.gradient_enabled})")

    def to_dict(self) -> dict:
        """Конвертирует в словарь для JSON сохранения"""
        return {
            'id': self.id,
            'class_id': self.class_id,
            'class_name': self.class_name,
            'x': self.x, 'y': self.y, 'w': self.w, 'h': self.h,
            'detected_shape': self.detected_shape,
            'outer_mask_polygon': self.outer_mask_polygon,
            'text_safe_polygon': self.text_safe_polygon,
            'mask_confidence': self.mask_confidence,
            'mask_status': self.mask_status,
            'mask_source': self.mask_source,
            'mask_centroid': self.mask_centroid,
            'confidence': self.confidence,
            'text_content': self.text_content,
            'original_text': self.original_text,
            'text_validated': self.text_validated,
            'font_family': self.font_family,

            # Styles
            'text_color': self.text_color,
            'stroke_enabled': self.stroke_enabled,
            'stroke_color': self.stroke_color,
            'stroke_width': self.stroke_width,
            'stroke_opacity': self.stroke_opacity,

            'double_stroke_enabled': self.double_stroke_enabled,
            'double_stroke_color': self.double_stroke_color,
            'double_stroke_width': self.double_stroke_width,
            'double_stroke_opacity': self.double_stroke_opacity,

            'glow_enabled': self.glow_enabled,
            'glow_color': self.glow_color,
            'glow_size': self.glow_size,
            'glow_spread': self.glow_spread,
            'glow_opacity': self.glow_opacity,

            'gradient_enabled': self.gradient_enabled,
            'gradient_color1': self.gradient_color1,
            'gradient_color2': self.gradient_color2,
            'gradient_angle': self.gradient_angle,
            'gradient_opacity': self.gradient_opacity,
            'gradient_blend_mode': self.gradient_blend_mode,
            'gradient_reverse': self.gradient_reverse,
            'gradient_align': self.gradient_align,
            'gradient_scale': self.gradient_scale,
            'gradient_type': self.gradient_type,

            # Формовка
            'computed_font_size': self.computed_font_size,
            'computed_leading': self.computed_leading,
            'form_shape': self.form_shape,
            'form_lines_count': self.form_lines_count,
            'form_success': self.form_success,
            'auto_centered_coords': self.auto_centered_coords,

            'notes': self.notes,
            'processed': self.processed,
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'BubbleData':
        """Восстанавливает объект из словаря, обрабатывая отсутствующие поля"""
        from dataclasses import fields
        valid_keys = {f.name for f in fields(cls)}
        filtered_data = {k: v for k, v in data.items() if k in valid_keys}

        return cls(**filtered_data)

    def update_from_style_detector(self, styles: Dict[str, Any]):
        """
        Обновляет поля на основе вывода StyleDetector.
        styles: словарь, возвращаемый detect_styles()
        """
        # Text
        self.text_color = styles.get("text_color", "#000000")

        # Stroke
        st = styles.get("stroke", {})
        self.stroke_enabled = bool(st.get("enabled", False))
        if self.stroke_enabled:
            self.stroke_color = st.get("color", "#FFFFFF")
            # Map 'size' (int from CV) or 'width' (from YOLO) to 'width' (float for data)
            self.stroke_width = _bounded_style_px(
                st.get("size") or st.get("width") or 0.0, 128.0,
            )
            self.stroke_opacity = float(st.get("opacity", 100.0))
        else:
            self.stroke_width = 0.0

        # Second stroke. Its width is the visible outer-ring width, not the
        # cumulative Photoshop effect size.
        st2 = styles.get("double_stroke", {})
        self.double_stroke_enabled = bool(st2.get("enabled", False))
        if self.double_stroke_enabled:
            self.double_stroke_color = st2.get("color", "#000000")
            self.double_stroke_width = _bounded_style_px(
                st2.get("size") or st2.get("width") or 0.0, 128.0,
            )
            self.double_stroke_opacity = float(st2.get("opacity", 100.0))
        else:
            self.double_stroke_width = 0.0

        # Glow
        gl = styles.get("glow", {})
        self.glow_enabled = bool(gl.get("enabled", False))
        if self.glow_enabled:
            self.glow_color = gl.get("color", "#FFFFFF")
            self.glow_size = _bounded_style_px(gl.get("size", 0.0), 250.0)
            self.glow_spread = float(gl.get("spread", 0.0))
            self.glow_opacity = float(gl.get("opacity", 75.0))
        else:
            self.glow_size = 0.0
            self.glow_spread = 0.0

        # Gradient
        gr = styles.get("gradient", {})
        self.gradient_enabled = bool(gr.get("enabled", False))
        if self.gradient_enabled:
            self.gradient_angle = float(gr.get("angle", 90.0))
            cols = gr.get("colors", [])
            if len(cols) >= 2:
                self.gradient_color1 = cols[0]
                self.gradient_color2 = cols[1]

    # Совместимость со старым именем свойства
    @property
    def glow_blur_radius(self) -> float:
        return self.glow_size

    @glow_blur_radius.setter
    def glow_blur_radius(self, value: float):
        self.glow_size = float(value)
