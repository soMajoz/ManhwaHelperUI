# utils/text_utils.py

class TextUtils:
    @staticmethod
    def contains_cjk(text: str) -> bool:
        if not text:
            return False

        for ch in text:
            cp = ord(ch)

            # Korean (Hangul)
            if (0xAC00 <= cp <= 0xD7AF) or (0x1100 <= cp <= 0x11FF) or (0x3130 <= cp <= 0x318F):
                return True

            # Japanese (Hiragana, Katakana, halfwidth katakana)
            if (0x3040 <= cp <= 0x309F) or (0x30A0 <= cp <= 0x30FF) or (0xFF65 <= cp <= 0xFF9F):
                return True

            # CJK Unified Ideographs + Extension A (основные китайские/кандзи)
            if (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF):
                return True

            # CJK extensions in supplementary planes (укрупненно одним диапазоном)
            if 0x20000 <= cp <= 0x2CEAF:
                return True

            # CJK Symbols and Punctuation (часто встречается рядом с CJK)
            if 0x3000 <= cp <= 0x303F:
                return True

        return False

    @staticmethod
    def sanitize_safe_text(safe_text: str) -> str:
        return "new_text" if TextUtils.contains_cjk(safe_text) else safe_text
