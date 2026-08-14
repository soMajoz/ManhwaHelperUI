"""Language-diverse, cached text variants for PSD-ground-truth extraction."""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from pathlib import Path


# These are only a resilient offline fallback.  In a normal extraction the
# source bubble is translated and stored in the cache below, so its content and
# line length are inherited from the editor's real dialogue.
FALLBACKS = {
    "en": (
        "We cannot turn back now.", "Stay close to me.", "This is only the beginning.",
        "I have a plan.", "Do you understand?", "Nothing will stop us today.",
        "The answer is right here.", "Wait until the signal.", "That was far too close.",
        "You made the right choice.", "I will protect everyone.", "There is still time.",
    ),
    "ko": (
        "이제는 물러설 수 없어.", "내 곁에 있어 줘.", "이건 시작에 불과해.",
        "나에게 계획이 있어.", "이해했어?", "오늘은 아무도 막지 못해.",
        "답은 바로 여기 있어.", "신호가 올 때까지 기다려.", "정말 아슬아슬했어.",
        "올바른 선택을 했어.", "모두를 지키겠어.", "아직 시간은 있어.",
    ),
    "ru": (
        "Теперь нельзя отступать.", "Оставайся рядом со мной.", "Это только начало.",
        "У меня есть план.", "Ты понимаешь?", "Сегодня нас не остановить.",
        "Ответ прямо перед нами.", "Жди условного сигнала.", "Это было слишком близко.",
        "Ты сделал верный выбор.", "Я всех защищу.", "Время ещё есть.",
    ),
}


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("\r", " ")).strip()


def _fallback(text: str, language: str) -> str:
    phrases = FALLBACKS[language]
    digest = hashlib.sha256(f"{language}\0{_normalise(text)}".encode("utf-8")).digest()
    phrase = phrases[int.from_bytes(digest[:4], "little") % len(phrases)]
    # Preserve the broad line count characteristic of the original bubble;
    # Photoshop does the final width-based reflow and Alt-drag centring.
    lines = max(1, min(4, len(re.findall(r"\r?\n", text)) + 1))
    if lines > 1:
        words = phrase.split(" ")
        if len(words) >= lines:
            chunks = [" ".join(words[round(i * len(words) / lines):round((i + 1) * len(words) / lines)]) for i in range(lines)]
            return "\r".join(chunk for chunk in chunks if chunk)
    return phrase


def _valid_translation(value: str, language: str) -> bool:
    """Reject translator error pages and responses in the wrong script."""
    value = _normalise(value)
    if not value or re.search(
        r"error\s*\d+|server error|that.?s an error|try again later|too many requests|captcha",
        value,
        re.I,
    ):
        return False
    script = {"ru": r"[А-Яа-яЁё]", "en": r"[A-Za-z]", "ko": r"[가-힣]"}[language]
    return bool(re.search(script, value))


class TranslationCache:
    """Translate source layer text once and persist it for repeatable resumes."""

    def __init__(self, path: Path) -> None:
        self.path = path
        try:
            self.values: dict[str, str] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self.values = {}

    def translate(self, text: str, language: str) -> str:
        source = _normalise(text)
        key = f"{language}\0{source}"
        if key in self.values and _valid_translation(self.values[key], language):
            return self.values[key]
        self.values.pop(key, None)
        translated = ""
        if source and os.environ.get("TEXT_VARIANTS_OFFLINE") != "1":
            # deep-translator uses requests without a timeout.  A bad network
            # must never leave Photoshop open while the extractor waits
            # forever, so isolate one translation in a daemon thread and use a
            # deterministic source-dependent fallback after a short deadline.
            result: dict[str, str] = {}

            def request_translation() -> None:
                try:
                    from deep_translator import GoogleTranslator

                    result["value"] = str(GoogleTranslator(source="auto", target=language).translate(source) or "").strip()
                except Exception:
                    result["value"] = ""

            worker = threading.Thread(target=request_translation, daemon=True)
            worker.start()
            worker.join(timeout=8.0)
            translated = result.get("value", "")
        value = translated if _valid_translation(translated, language) else _fallback(text, language)
        self.values[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.values, ensure_ascii=False, indent=2), encoding="utf-8")
        return value


def language_variant(source_text: str, variant: str, cache: TranslationCache) -> tuple[str | None, str | None, str | None]:
    """Return (text, font, augmentation), using the layer's own dialogue."""
    if variant == "original":
        return None, None, None
    # Legacy forms preserve the source layer's original styles.  The explicit
    # forms below are the balanced supervision set: no effect, one outline,
    # glow only and double outline for every language.
    effect, separator, language = variant.partition("_")
    if not separator:
        language, effect = variant, None
    if language not in {"ru", "en", "ko"}:
        raise ValueError(f"Unknown variant: {variant}")
    font = {"ru": None, "en": "ArialMT", "ko": "MalgunGothic"}[language]
    return cache.translate(source_text, language), font, effect
