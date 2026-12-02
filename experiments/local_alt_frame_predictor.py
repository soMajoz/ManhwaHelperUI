# -*- coding: utf-8 -*-
"""Pure-local paragraph-frame predictor fitted to offline Photoshop ground truth."""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from statistics import median

import numpy as np
from fontTools.ttLib import TTCollection, TTFont

LINE_COUNTS = (1, 2, 2, 2)
# Global head extrema are deliberately excluded: fonts such as Cambria contain
# rare ornament glyphs several em outside the normal text box.
MODEL_METRIC_NAMES = (
    "hhea_descent",
    "typo_ascent",
    "typo_line_gap",
    "cyrillic_cap_outline_height",
)
FONT_ROOTS = (
    Path(r"C:\Windows\Fonts"),
    Path.home() / r"AppData\Local\Microsoft\Windows\Fonts",
    Path(__file__).resolve().parent / "assets" / "fonts",
)


def split_case_id(case_id: str) -> tuple[str, float, int]:
    font, size, index = case_id.rsplit("_", 2)
    return font, float(size), int(index)


@lru_cache(maxsize=1)
def font_index() -> dict[str, tuple[Path, int]]:
    result: dict[str, tuple[Path, int]] = {}
    for root in FONT_ROOTS:
        if not root.exists():
            continue
        for path in root.iterdir():
            if path.suffix.lower() not in {".ttf", ".otf", ".ttc"}:
                continue
            try:
                count = len(TTCollection(path, lazy=True).fonts) if path.suffix.lower() == ".ttc" else 1
                for font_number in range(count):
                    font = TTFont(path, fontNumber=font_number, lazy=True)
                    for record in font["name"].names:
                        if record.nameID == 6:
                            result.setdefault(record.toUnicode(), (path, font_number))
                    font.close()
            except Exception:
                continue
    return result


@lru_cache(maxsize=128)
def font_metrics(postscript_name: str) -> tuple[float, ...]:
    location = font_index().get(postscript_name)
    if location is None:
        raise LookupError(f"Font file not found for PostScript name: {postscript_name}")
    path, font_number = location
    font = TTFont(path, fontNumber=font_number, lazy=True)
    units = float(font["head"].unitsPerEm)
    hhea, os2 = font["hhea"], font["OS/2"]
    values = (
        hhea.ascent / units,
        -hhea.descent / units,
        hhea.lineGap / units,
        os2.sTypoAscender / units,
        -os2.sTypoDescender / units,
        os2.sTypoLineGap / units,
        os2.usWinAscent / units,
        os2.usWinDescent / units,
        getattr(os2, "sxHeight", 0) / units,
        getattr(os2, "sCapHeight", 0) / units,
        font["head"].yMax / units,
        -font["head"].yMin / units,
    )
    font.close()
    return values


@lru_cache(maxsize=128)
def reference_cap_height(postscript_name: str) -> float:
    """Outline height of non-descending capitals; raster AABB is not used."""
    path, font_number = font_index()[postscript_name]
    font = TTFont(path, fontNumber=font_number, lazy=True)
    cmap, glyphs = font.getBestCmap(), font["glyf"]
    heights = []
    # Stable non-descending capitals matching the Cyrillic calibration script.
    # Deliberately exclude Д/Ц/Щ whose outlines extend below the baseline.
    for char in "СТРОКА":
        glyph_name = cmap.get(ord(char))
        if glyph_name is None:
            continue
        glyph = glyphs[glyph_name]
        glyph.recalcBounds(glyphs)
        heights.append(glyph.yMax - glyph.yMin)
    if not heights:  # Fonts without Cyrillic use a neutral Latin capital.
        glyph = glyphs[cmap[ord("H")]]
        glyph.recalcBounds(glyphs)
        heights = [glyph.yMax - glyph.yMin]
    # Median rejects round-glyph optical overshoots and any hanging elements.
    value = median(heights) / float(font["head"].unitsPerEm)
    font.close()
    return value


def model_font_features(postscript_name: str) -> list[float]:
    metrics = font_metrics(postscript_name)
    return [metrics[1], metrics[3], metrics[5], reference_cap_height(postscript_name)]


def font_inset_ratio(postscript_name: str, coefficients: list[float] | np.ndarray) -> float:
    # Old OS/2 tables without sCapHeight are handled by CoolType's outline
    # fallback. Flat-cap median matches that path without counting overshoots.
    if font_metrics(postscript_name)[9] <= 0:
        return reference_cap_height(postscript_name)
    return float(np.dot([*model_font_features(postscript_name), 1.0], coefficients))


def features(case_id: str) -> list[float]:
    font, size, index = split_case_id(case_id)
    lines = LINE_COUNTS[index]
    leading = size * 1.2
    # All font-table values are converted to pixels at the requested size.
    # Text characters are intentionally absent: descender ink must not enlarge
    # a paragraph frame when line layout is unchanged.
    return [leading * (lines - 1), *(size * value for value in model_font_features(font)), 1.0]


def _fit(x: np.ndarray, y: np.ndarray, ridge: float = 1e-3) -> np.ndarray:
    penalty = np.eye(x.shape[1]) * ridge
    penalty[-1, -1] = 0.0
    return np.linalg.solve(x.T @ x + penalty, x.T @ y)


def _scores(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    errors = np.abs(predicted - actual)
    return {
        "mae_px": float(errors.mean()),
        "max_error_px": float(errors.max()),
        "within_1px": float(np.mean(errors <= 1.0)),
    }


def require_parity(report: dict) -> None:
    """Block any integration/export while an independent font fails parity."""
    gate = report.get("parity_gate", {})
    if not gate.get("passed", False):
        raise RuntimeError(
            f"Alt-frame parity gate failed (required max error "
            f"{gate.get('required_max_error_px', 'unknown')} px)"
        )


def predict_min_height(
    postscript_name: str,
    font_size: float,
    leading: float,
    line_count: int,
    coefficients: list[float],
    *,
    vertical_scale: float = 100.0,
    faux_bold: bool = False,
    faux_italic: bool = False,
    baseline_shift: float = 0.0,
    layer_stroke_px: float = 0.0,
    dpi: float = 72.0,
    quantize: bool = True,
) -> float:
    """Predict Photoshop's final Alt-drag frame without rendering any text."""
    if line_count < 1 or font_size <= 0 or leading <= 0:
        raise ValueError("font_size, leading and line_count must be positive")
    # CoolType paragraph availability is independent of verticalScale and faux
    # italic. Faux bold expands the frame by its measured outline strength.
    _ = vertical_scale, faux_italic, baseline_shift, layer_stroke_px
    # Photoshop keeps paragraph-frame geometry in text-space: changing document
    # DPI scales rendered ink, but not the numeric frame inset or leading.
    _ = dpi
    em_px = font_size
    bold_inset = em_px * (5.0 / 384.0) if faux_bold else 0.0
    height = leading * (line_count - 1) + em_px * font_inset_ratio(postscript_name, coefficients) + bold_inset
    return math.ceil(height * 16.0) / 16.0 if quantize else height


def fit_and_report(probe_path: Path, output: Path) -> dict:
    rows = json.loads(probe_path.read_text(encoding="utf-8"))
    y = np.asarray([row["minH"] for row in rows])
    fonts = np.asarray([split_case_id(row["id"])[0] for row in rows])
    sizes = np.asarray([split_case_id(row["id"])[1] for row in rows])
    indices = np.asarray([split_case_id(row["id"])[2] for row in rows])
    interline = sizes * 1.2 * np.asarray([LINE_COUNTS[index] - 1 for index in indices])

    def fit_font_ratio(train: np.ndarray) -> np.ndarray:
        train_fonts = sorted(set(fonts[train]))
        design, targets = [], []
        for font in train_fonts:
            if font_metrics(font)[9] <= 0:
                continue
            selected = train & (fonts == font)
            design.append([*model_font_features(font), 1.0])
            targets.append(float(np.mean((y[selected] - interline[selected]) / sizes[selected])))
        return np.linalg.lstsq(np.asarray(design), np.asarray(targets), rcond=None)[0]

    def predict(coef: np.ndarray, selected: np.ndarray) -> np.ndarray:
        ratios = np.asarray([font_inset_ratio(font, coef) for font in fonts[selected]])
        return interline[selected] + sizes[selected] * ratios

    all_rows = np.ones(len(rows), dtype=bool)
    coefficients = fit_font_ratio(all_rows)
    holdouts = {}
    for heldout in sorted(set(fonts)):
        train, test = fonts != heldout, fonts == heldout
        holdouts[heldout] = {"cases": int(test.sum()), **_scores(y[test], predict(fit_font_ratio(train), test))}
    report = {
        "model": "leading + hhea/OS2 geometry; legacy fonts use median flat-cap outline height",
        "cases": len(rows),
        "fonts": sorted(set(fonts)),
        "training": _scores(y, predict(coefficients, all_rows)),
        "leave_one_font_out": holdouts,
        "parity_gate": {
            "required_max_error_px": 1.0,
            "passed": max(item["max_error_px"] for item in holdouts.values()) <= 1.0,
        },
        "mean_ink_below_frame_px": float(np.mean([row["bottomOvershoot"] for row in rows])),
        "max_ink_below_frame_px": float(max(row["bottomOvershoot"] for row in rows)),
        "coefficients": coefficients.tolist(),
        "metric_names": MODEL_METRIC_NAMES,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(fit_and_report(Path("tmp/alt_frame_probe/report.json"), Path("tmp/alt_frame_probe/predictor.json")), ensure_ascii=False, indent=2))
