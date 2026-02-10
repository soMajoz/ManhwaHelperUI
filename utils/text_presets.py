from dataclasses import dataclass, field
from typing import Dict, Any, Optional
import json
import os
import copy


@dataclass
class StrokeSettings:
    enabled: bool = False
    size: int = 3  # Размер в пикселях
    color_hex: str = "FFFFFF"  # Цвет обводки
    position: str = "outside"  # outside, inside, center
    opacity: int = 100  # Непрозрачность (0-100)

    def to_dict(self): return self.__dict__.copy()

    @staticmethod
    def from_dict(data): return StrokeSettings(**{k: v for k, v in (data or {}).items() if k in StrokeSettings.__dataclass_fields__})


@dataclass
class GlowSettings:
    """Параметры внешнего свечения для экспорта в Photoshop. Всегда заданы в default; enabled=False = эффект выключен."""
    enabled: bool = False
    color_hex: str = "000000"
    size: float = 10.0  # Размытие (px)
    spread: float = 0.0  # Размах 0–100
    opacity: float = 100.0  # 0–100

    def to_dict(self): return self.__dict__.copy()

    @staticmethod
    def from_dict(data):
        if not data:
            return GlowSettings()
        return GlowSettings(**{k: v for k, v in data.items() if k in GlowSettings.__dataclass_fields__})


@dataclass
class GradientSettings:
    """Параметры градиента для экспорта в Photoshop. Всегда заданы в default; enabled=False = эффект выключен."""
    enabled: bool = False
    color_hex_1: str = "000000"
    color_hex_2: str = "FFFFFF"
    angle: float = 90.0
    opacity: float = 100.0
    blend_mode: str = "normal"
    reverse: bool = False
    align: bool = True
    scale: float = 100.0
    type: str = "linear"  # linear, radial, angle, reflected, diamond

    def to_dict(self): return self.__dict__.copy()

    @staticmethod
    def from_dict(data):
        if not data:
            return GradientSettings()
        return GradientSettings(**{k: v for k, v in data.items() if k in GradientSettings.__dataclass_fields__})


@dataclass
class TextStyle:
    font_name: str = "ArialMT"
    font_size: float = 30.0
    color_hex: str = "000000"

    # --- НОВЫЕ ТИПОГРАФСКИЕ ФЛАГИ ---
    faux_bold: bool = False  # Псевдополужирный
    faux_italic: bool = False  # Псевдокурсив
    all_caps: bool = False  # Все прописные (TT)
    small_caps: bool = False  # Капители
    subscript: bool = False  # Подстрочный
    superscript: bool = False  # Надстрочный
    underline: bool = False  # Подчеркнутый
    strikethrough: bool = False  # Зачеркнутый

    # Лигатуры и OpenType фичи
    ligatures: bool = True  # Стандартные лигатуры
    discretionary_ligatures: bool = False
    contextual_alternates: bool = False
    alternate_ligatures: bool = False  # Расширенные лигатуры? (обычно это Stylistic Alternates)
    old_style: bool = False  # Минускульные цифры (OldStyle)
    fractions: bool = False  # Дроби
    ordinals: bool = False  # Порядковые

    # --- ОБВОДКА (STROKE) ---
    stroke: StrokeSettings = field(default_factory=StrokeSettings)
    # --- СВЕЧЕНИЕ (GLOW) — для экспорта в Photoshop ---
    glow: GlowSettings = field(default_factory=GlowSettings)
    # --- ГРАДИЕНТ — для экспорта в Photoshop ---
    gradient: GradientSettings = field(default_factory=GradientSettings)

    # ... старые поля (scale, tracking, padding) ...
    leading: Any = "auto"
    tracking: int = 0
    horizontal_scale: int = 100
    vertical_scale: int = 100
    padding_x: int = 0
    padding_y: int = 0
    anti_alias_method: str = "sharp"
    justification: str = "center"
    hanging_punctuation: bool = False
    hyphenation: bool = False

    def to_dict(self):
        d = self.__dict__.copy()
        d['stroke'] = self.stroke.to_dict()
        d['glow'] = self.glow.to_dict()
        d['gradient'] = self.gradient.to_dict()
        return d

    @staticmethod
    def from_dict(data):
        data = copy.copy(data) if data else {}
        if 'stroke' in data:
            data['stroke'] = StrokeSettings.from_dict(data['stroke'])
        if 'glow' in data:
            data['glow'] = GlowSettings.from_dict(data['glow'])
        else:
            data['glow'] = GlowSettings()
        if 'gradient' in data:
            data['gradient'] = GradientSettings.from_dict(data['gradient'])
        else:
            data['gradient'] = GradientSettings()
        return TextStyle(**{k: v for k, v in data.items() if k in TextStyle.__dataclass_fields__})


def full_default_text_style() -> TextStyle:
    """
    Абстрактный стиль по умолчанию со всеми параметрами для экспорта в Photoshop.
    В каждом пресете стиль 'default' должен содержать все поля; при экспорте
    мы всегда отправляем в PS полный набор (например, свечение с enabled=false).
    """
    return TextStyle(
        font_name="ArialMT",
        font_size=30.0,
        color_hex="000000",
        stroke=StrokeSettings(enabled=False, size=3, color_hex="FFFFFF", position="outside", opacity=100),
        glow=GlowSettings(enabled=False, color_hex="000000", size=10.0, spread=0.0, opacity=100.0),
        gradient=GradientSettings(enabled=False, color_hex_1="000000", color_hex_2="FFFFFF", angle=90.0, opacity=100.0,
                                 blend_mode="normal", reverse=False, align=True, scale=100.0, type="linear"),
        leading="auto", tracking=0, horizontal_scale=100, vertical_scale=100,
        padding_x=0, padding_y=0, anti_alias_method="sharp", justification="center",
        hanging_punctuation=False, hyphenation=False,
    )


def merge_style(base: TextStyle, override: Optional[TextStyle]) -> TextStyle:
    """
    Слияние стилей: base — полный default со всеми параметрами, override — частичные переопределения.
    Возвращает новый TextStyle, в котором все поля из base, перезаписанные полями из override
    (вложенные stroke/glow/gradient сливаются по полям).
    """
    if not override:
        return copy.deepcopy(base)
    base_d = base.to_dict()
    override_d = override.to_dict()
    for k, v in override_d.items():
        if k == "stroke" and isinstance(v, dict):
            base_d["stroke"] = {**base_d.get("stroke", {}), **v}
        elif k == "glow" and isinstance(v, dict):
            base_d["glow"] = {**base_d.get("glow", {}), **v}
        elif k == "gradient" and isinstance(v, dict):
            base_d["gradient"] = {**base_d.get("gradient", {}), **v}
        else:
            base_d[k] = v
    return TextStyle.from_dict(base_d)


@dataclass
class TitlePreset:
    name: str
    # Словарь: "имя_класса_нейросети" -> TextStyle. Обязателен ключ "default" с полным набором параметров.
    styles: Dict[str, TextStyle] = field(default_factory=dict)

    def get_style(self, class_name: str) -> TextStyle:
        """
        Возвращает стиль для конкретного класса (speech, scream и т.д.).
        Если для класса нет настройки, возвращает стиль 'default'.
        """
        if class_name in self.styles:
            return self.styles[class_name]
        return self.styles.get("default", full_default_text_style())

    def get_style_merged(self, class_name: str) -> TextStyle:
        """
        Возвращает стиль для экспорта: слияние default (полная база) и переопределений класса.
        В JSX всегда отправляются все эффекты (stroke/glow/gradient), с enabled=true/false по merged.
        """
        base = self.styles.get("default") or full_default_text_style()
        override = self.styles.get(class_name) if class_name != "default" else None
        return merge_style(base, override)

    def to_dict(self):
        return {
            "name": self.name,
            "styles": {k: v.to_dict() for k, v in self.styles.items()}
        }

    @staticmethod
    def from_dict(data):
        preset = TitlePreset(name=data["name"])
        if "styles" in data:
            for cls_name, style_data in data["styles"].items():
                preset.styles[cls_name] = TextStyle.from_dict(style_data)
        return preset


class PresetManager:
    def __init__(self, filename="presets.json"):
        self.filename = filename
        self.presets: Dict[str, TitlePreset] = {}
        self.load_presets()

        if not self.presets:
            self._create_defaults()

    def _create_defaults(self):
        # Пример пресета: default — полная база (все эффекты заданы, при необходимости выключены)
        solo = TitlePreset(name="Solo Leveling Example")
        full = full_default_text_style()
        solo.styles["default"] = merge_style(full, TextStyle(
            font_name="AnimeAce-BB",
            font_size=18.0,
            leading=24,
            padding_x=10,
            padding_y=5,
        ))
        solo.styles["speech"] = merge_style(solo.styles["default"], None)

        # 2. Крики (Screams) - Жирный, красный, сжатый
        solo.styles["screams"] = TextStyle(
            font_name="CCWildWords-Roman",
            font_size=28.0,
            color_hex="FF0000",
            tracking=50,
            horizontal_scale=85,  # Узкие буквы
            padding_x=0,  # Текст на весь бабл
            padding_y=0
        )

        # 3. Мысли (Thought) - Серый
        solo.styles["thought"] = TextStyle(
            font_name="AnimeAce-BB",
            font_size=16.0,
            color_hex="505050",
            padding_x=15,
            padding_y=10
        )

        # 4. Квадрат (Square) - для описаний
        solo.styles["square"] = TextStyle(
            font_name="Arial-BoldMT",
            font_size=16.0,
            justification="left",
            padding_x=5,
            padding_y=5
        )

        self.presets["Solo Leveling Example"] = solo
        self.save_presets()

    def get_preset(self, name):
        return self.presets.get(name)

    def save_presets(self):
        data = {name: p.to_dict() for name, p in self.presets.items()}
        with open(self.filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4, ensure_ascii=False)

    def load_presets(self):
        if not os.path.exists(self.filename):
            return
        try:
            with open(self.filename, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for name, p_data in data.items():
                    preset = TitlePreset.from_dict(p_data)
                    # Гарантируем полный default: сливаем с full_default, чтобы все ключи были заданы
                    full = full_default_text_style()
                    if "default" not in preset.styles:
                        preset.styles["default"] = full
                    else:
                        preset.styles["default"] = merge_style(full, preset.styles["default"])
                    self.presets[name] = preset
        except Exception as e:
            print(f"Preset Load Error: {e}")
