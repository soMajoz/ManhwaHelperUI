
from PyQt6.QtCore import QSettings

settings = QSettings("ManhwaHelper", "UI")
print(f"File path: {settings.fileName()}")
print("--- stored values ---")
for key in settings.allKeys():
    val = settings.value(key)
    print(f"{key}: {val} (type: {type(val)})")

# Check specifically OCR
ocr_lang = settings.value("ocr_language")
print(f"ocr_language: '{ocr_lang}'")

# Known keys in Refactored
refactored_keys = [
    "Korean (Манхва)",
    "Japanese (Манга)",
    "Chinese (Маньхуа)",
    "English",
    "Russian (Ру)"
]
print(f"Is '{ocr_lang}' in refactored keys? {ocr_lang in refactored_keys}")
