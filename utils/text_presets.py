from dataclasses import dataclass, field
from typing import Dict, Any
import json
import os

from dataclasses import dataclass, field
from typing import Dict, Any, Optional


@dataclass
class StrokeSettings:
    enabled: bool = False
    size: int = 3  # Размер в пикселях
    color_hex: str = "FFFFFF"  # Цвет обводки
    position: str = "outside"  # outside, inside, center
    opacity: int = 100  # Непрозрачность (0-100)

    def to_dict(self): return self.__dict__

    @staticmethod
    def from_dict(data): return StrokeSettings(**data)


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
        return d

    @staticmethod
    def from_dict(data):
        if 'stroke' in data:
            data['stroke'] = StrokeSettings.from_dict(data['stroke'])
        return TextStyle(**data)


@dataclass
class TitlePreset:
    name: str
    # Словарь: "имя_класса_нейросети" -> TextStyle
    styles: Dict[str, TextStyle] = field(default_factory=dict)

    def get_style(self, class_name: str) -> TextStyle:
        """
        Возвращает стиль для конкретного класса (speech, scream и т.д.).
        Если для класса нет настройки, возвращает стиль 'default'.
        """
        # 1. Точное совпадение (например 'screams')
        if class_name in self.styles:
            return self.styles[class_name]

        # 2. Фолбек на default
        return self.styles.get("default", TextStyle())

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
        # Пример пресета
        solo = TitlePreset(name="Solo Leveling Example")

        # 1. Дефолтный стиль (обычная речь)
        solo.styles["default"] = TextStyle(
            font_name="AnimeAce-BB",
            font_size=18.0,
            leading=24,
            padding_x=10,  # Небольшой отступ от краев
            padding_y=5
        )
        # Явное указание для speech
        solo.styles["speech"] = solo.styles["default"]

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
        if not os.path.exists(self.filename): return
        try:
            with open(self.filename, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for name, p_data in data.items():
                    self.presets[name] = TitlePreset.from_dict(p_data)
        except Exception as e:
            print(f"Preset Load Error: {e}")
