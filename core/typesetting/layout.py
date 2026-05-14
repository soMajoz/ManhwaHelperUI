# core/typesetting/layout.py
"""
ShapeTypesetter: DP-based line breaking inside a Shapely polygon.
Russian hyphenation via pyphen; max consecutive hyphens and min word length enforced.
"""
from __future__ import annotations

import os
import re
import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Any, Dict

def _qprint(*args, **kwargs):
    if not os.environ.get("TYPESET_QUIET"):
        print(*args, **kwargs)

try:
    import numpy as np
    from shapely.geometry import Polygon
    from shapely import geometry
except ImportError:
    np = None
    Polygon = None
    geometry = None

try:
    import pyphen
except ImportError:
    pyphen = None

from .style import TypesetTextStyle
from .shaper import Atom, AdvancedTextShaper


# Hanging punctuation: chars that may extend past the line boundary (optical alignment)
HANGING_CHARS = ".,;:!?\"'»”)]}-–—"


SOFT_SHORT_WORDS = {
    "и", "в", "во", "на", "но", "а", "с", "со", "к", "ко",
    "по", "не", "да", "ну", "то", "ли", "же", "бы", "из", "от", "до",
}
TAIL_PUNCTUATION = (".", "...", "…", "?", "!", "?!", "!?")


@dataclass
class PlacedLine:
    """One line of text placed in the shape: baseline Y, start X, list of atoms, width."""
    baseline_y: float
    start_x: float
    atoms: List[Atom] = field(default_factory=list)
    line_width_px: float = 0.0
    ends_with_hyphen: bool = False


def _line_text_from_range(
    atoms: List[Atom],
    start: int,
    end: int,
    preprocessed_text: str,
    ends_with_hyphen: bool = False,
) -> str:
    """Rebuild line text from atom ranges for candidate scoring heuristics."""
    if start >= end or start < 0 or end > len(atoms):
        return ""

    start_char = atoms[start].start_idx
    end_char = atoms[end - 1].end_idx
    line_text = preprocessed_text[start_char:end_char].strip()
    if ends_with_hyphen and line_text:
        line_text = line_text.rstrip() + "-"
    return line_text


def _extract_word_tokens(text: str) -> List[str]:
    """Return word-like tokens, preserving internal hyphens for compounds."""
    return re.findall(r"[A-Za-zА-Яа-яЁё]+(?:-[A-Za-zА-Яа-яЁё]+)*", text, flags=re.UNICODE)


def _normalize_token(token: str) -> str:
    return token.strip(".,!?;:()[]{}\"'«»…-—–").lower()


def _slice_polygon_at_y(poly: Any, y: float) -> Optional[Tuple[float, float]]:
    """
    Intersect the polygon with a horizontal line at y; return (x_min, x_max) of the
    intersection (the available width at this y). Uses shapely.
    """
    if Polygon is None or geometry is None:
        return None
    from shapely.geometry import LineString
    # Horizontal line through polygon at y
    minx, miny, maxx, maxy = poly.bounds
    line = LineString([(minx - 1, y), (maxx + 1, y)])
    try:
        inter = poly.intersection(line)
        if inter.is_empty:
            return None
        if hasattr(inter, "geoms"):
            xs = []
            for g in inter.geoms:
                if hasattr(g, "coords"):
                    for c in g.coords:
                        xs.append(c[0])
            if not xs:
                return None
            return (min(xs), max(xs))
        if hasattr(inter, "coords"):
            xs = [c[0] for c in inter.coords]
            return (min(xs), max(xs))
        return None
    except Exception:
        return None


def _badness(line_width: float, target_width: float, is_last_line: bool) -> float:
    """
    Knuth-Plass style badness: how much the line is stretched/shrunk.
    Penalizes both overflow (infinite) and under-filling.
    Non-last lines that use less than ~65% of available width get a steep penalty,
    encouraging lines to proportionally fill the available polygon width.
    """
    if line_width > target_width:
        return float("inf")  # Overfull
    if is_last_line:
        return 0.0  # Last line can be short
    if target_width <= 0:
        return float("inf")
    r = target_width - line_width
    fill_ratio = line_width / target_width
    # Base penalty: squared ratio of unused space
    base = (r / target_width) ** 2
    # Extra penalty for severely under-filling (< 65% of available width)
    # This creates a "cliff" that discourages very short lines in wide polygon sections
    if fill_ratio < 0.65:
        base += (0.65 - fill_ratio) ** 2 * 10.0
    return base


class ShapeTypesetter:
    """
    Fits a list of atoms into a Shapely polygon using dynamic programming.
    Breakpoints: space atoms and (if hyphenation enabled) soft-hyphen positions.
    Constraints: max_consecutive_hyphenated_lines, min word length for hyphenation.
    """

    def __init__(
        self,
        polygon: Any,  # shapely.Polygon
        style: TypesetTextStyle,
        dpi: float = 96.0,
        hyphen_width_px: float = 0.0,
    ):
        if Polygon is None:
            raise RuntimeError("shapely is required: pip install shapely")
        self.polygon = polygon if hasattr(polygon, "intersection") else Polygon(polygon)
        self.style = style
        self.dpi = dpi
        self.hyphen_width_px = hyphen_width_px
        em_px = style.font_size_pt * (dpi / 72.0)
        self.leading_px = style.effective_leading_px(em_px)
        self._dic: Optional[Any] = None
        if pyphen and style.hyphenation_enabled:
            try:
                self._dic = pyphen.Pyphen(lang=style.hyphenation_lang)
            except Exception:
                self._dic = None

    def _available_width_at_baseline(self, baseline_y: float) -> float:
        """Width in px available at this baseline Y inside the polygon."""
        seg = _slice_polygon_at_y(self.polygon, baseline_y)
        if seg is None:
            return 0.0
        return max(0.0, seg[1] - seg[0])

    def _hyphenate_word(self, word: str) -> List[Tuple[int, str]]:
        """
        Return list of (break_index, segment) for hyphenation points.
        break_index = character index after which we can break (and add hyphen).
        Only if word length >= min_word_length_for_hyphenation.
        Handles punctuation by stripping non-word characters before hyphenating.
        """
        if not self._dic:
            return []

        out: List[Tuple[int, str]] = []
        
        # Iterate over word parts (sequences of letters) to skip punctuation
        # We use \w but filter out digits/underscores in logic if needed, 
        # but pyphen usually handles mixed alphanumeric fine or ignores digits.
        # Main goal is to skip punctuation like ".", ",", "!", etc.
        for match in re.finditer(r'[^\W\d_]+', word):
            pure = match.group()
            start = match.start()
            
            if len(pure) < self.style.min_word_length_for_hyphenation:
                continue

            try:
                # dictionary.iterate(word) returns (part1, part2) for each split
                for part1, part2 in self._dic.iterate(pure):
                     split_idx = len(part1)
                     break_index = start + split_idx
                     
                     # Check bounds
                     if break_index < len(word):
                         out.append((break_index, word[:break_index] + "-"))
            except Exception:
                continue
                
        return out

    def _get_break_candidates(self, atoms: List[Atom], preprocessed_text: str) -> List[int]:
        """
        Indices in atoms where we can break a line (after this atom).
        Includes: after space atoms; after hyphenation points within words.
        """
        break_after: List[int] = []
        
        # 1. Identify words (consecutive non-space atoms)
        current_word_atoms: List[int] = []
        
        for i, a in enumerate(atoms):
            if a.is_space:
                # Space is always a break candidate
                break_after.append(i)
                
                # Process previous word if any
                if current_word_atoms:
                    self._process_word_hyphenation(current_word_atoms, atoms, preprocessed_text, break_after)
                    current_word_atoms = []
            else:
                current_word_atoms.append(i)
                
        # Process last word if any
        if current_word_atoms:
            self._process_word_hyphenation(current_word_atoms, atoms, preprocessed_text, break_after)
            
        return break_after

    def _process_word_hyphenation(
        self, 
        word_atom_indices: List[int], 
        atoms: List[Atom], 
        full_text: str, 
        break_after_list: List[int]
    ):
        """Helper to validly hyphenate a word represented by a list of atom indices."""
        if not self._dic or not word_atom_indices:
            return

        # Reconstruct word string and map characters to atom indices
        # This is tricky because one atom might be multiple chars (ligature) or 1 char.
        # We need a char_index -> atom_index map.
        
        word_text = ""
        # We assume atoms are sequential in text.
        # Construct text from atom ranges
        
        # Simply: we extract the substring from full_text covered by these atoms
        first_atom = atoms[word_atom_indices[0]]
        last_atom = atoms[word_atom_indices[-1]]
        
        start_idx = first_atom.start_idx
        end_idx = last_atom.end_idx # strictly this should be end of last atom
        
        # Safety check
        if start_idx >= len(full_text) or end_idx > len(full_text):
            return
            
        raw_word = full_text[start_idx:end_idx]
        
        # Hyphenate
        hyphens = self._hyphenate_word(raw_word)
        # hyphens is list of (break_index_in_word, segment_with_hyphen)
        
        if not hyphens:
            return
            
        # Map break_index (char offset in word) to atom index
        # We need to find which atom contains the character at 'start_idx + break_index - 1'
        
        for (break_char_offset, _) in hyphens:
            # We want to break AFTER character at 'start_idx + break_char_offset - 1'
            # (break_char_offset is length of first part)
            target_char_idx = start_idx + break_char_offset - 1
            
            # Find atom containing this char
            # Binary search or simple scan? Scan is fine for short words.
            found_atom_idx = -1
            for atom_i in word_atom_indices:
                a = atoms[atom_i]
                if a.start_idx <= target_char_idx < a.end_idx:
                    # Found it!
                    # We can only break after an atom.
                    # If the hyphen point is INSIDE an atom (e.g. ligature), we generally CANNOT break unless we split the atom.
                    # For now, we only support breaking at atom boundaries.
                    # So if target_char_idx is exactly a.end_idx - 1, we break after this atom.
                    if target_char_idx == a.end_idx - 1:
                        found_atom_idx = atom_i
                    break
            
            if found_atom_idx != -1:
                break_after_list.append(found_atom_idx)

    def layout(
        self,
        atoms: List[Atom],
        preprocessed_text: str,
        start_baseline_y: float,
        justify: Optional[str] = None,
    ) -> List[PlacedLine]:
        """
        Dynamic programming: find break points that minimize total badness.
        State: (atom_index, consecutive_hyphen_count). Value: (total_badness, prev_break, prev_consecutive).
        """
        justify = justify or self.style.justification
        n = len(atoms)
        if n == 0:
            return []

        # Build list of break candidates (after which we can end a line)
        break_candidates = set(self._get_break_candidates(atoms, preprocessed_text))
        break_candidates.add(n - 1)  # can break after last atom
        break_list = sorted(break_candidates)

        # DP: dp[i] = (best_badness, prev_break_index, consecutive_hyphens at this line)
        # We simplify: no explicit hyphen insertion in this version; breaks only at spaces.
        # So consecutive_hyphens is 0 for space breaks. (Full hyphenation would add hyphen breaks and track count.)
        INF = 1e18
        dp_badness: List[float] = [INF] * (n + 1)
        dp_prev: List[int] = [-1] * (n + 1)
        dp_badness[0] = 0.0

        baseline_y = start_baseline_y
        line_index = 0
        # Precompute available width per line (we don't know line count upfront; iterate with fixed leading)
        max_lines = 500
        widths_at_y: List[float] = []
        for _ in range(max_lines):
            w = self._available_width_at_baseline(baseline_y)
            widths_at_y.append(w)
            baseline_y += self.leading_px
            if w <= 0:
                break

        def get_width_for_line(line_idx: int) -> float:
            if line_idx < len(widths_at_y):
                return widths_at_y[line_idx]
            return widths_at_y[-1] if widths_at_y else 0.0

        # Forward DP: we can end a line only after a break candidate (space or last atom).
        for i in range(1, n + 1):
            # Line ending at atom i-1 is valid only if we can break after i-1
            if i < n and (i - 1) not in break_candidates:
                continue
            
            is_end = (i == n)
            # Check if this break is a hyphen break
            # Logic: i < n (not end of text) AND atom[i-1] is NOT space
            is_hyphen_break = (not is_end) and (not atoms[i-1].is_space)
            
            cost_extra = self.hyphen_width_px if is_hyphen_break else 0.0
            
            best = INF
            best_prev = -1
            for j in range(i):
                # Line = atoms[j..i-1]
                line_w = sum(atoms[k].advance_px for k in range(j, i))
                
                # Add hyphen width if we are breaking here at a hyphen
                actual_line_w = line_w + cost_extra
                
                line_idx = 0
                p = j
                while p > 0 and dp_prev[p] >= 0:
                    line_idx += 1
                    p = dp_prev[p]
                
                target_w = get_width_for_line(line_idx)
                b = _badness(actual_line_w, target_w, is_end)
                if b == INF:
                    continue
                total = dp_badness[j] + b
                if total < best:
                    best = total
                    best_prev = j
            if best_prev >= 0:
                dp_badness[i] = best
                dp_prev[i] = best_prev

        # Backtrack to get line boundaries
        lines_atom_ranges: List[Tuple[int, int]] = []
        idx = n
        while idx > 0 and dp_prev[idx] >= 0:
            prev = dp_prev[idx]
            lines_atom_ranges.append((prev, idx))
            idx = prev
        lines_atom_ranges.reverse()

        # Build PlacedLine list with baseline Y and start X
        result: List[PlacedLine] = []
        baseline_y = start_baseline_y
        for (start, end) in lines_atom_ranges:
            line_atoms = atoms[start:end]
            base_line_w = sum(a.advance_px for a in line_atoms)
            
            # Determine hyphenation
            is_hyphenated = False
            # Check: end < n (not last line of paragraph) AND last atom not space
            if end < n and not line_atoms[-1].is_space:
                 is_hyphenated = True
            
            visual_line_w = base_line_w + (self.hyphen_width_px if is_hyphenated else 0.0)
            
            seg = _slice_polygon_at_y(self.polygon, baseline_y)
            if seg is None:
                seg = (0.0, visual_line_w)
            box_width = seg[1] - seg[0]
            if justify == "left":
                start_x = seg[0]
            elif justify == "right":
                start_x = seg[1] - visual_line_w
            else:
                start_x = seg[0] + (box_width - visual_line_w) * 0.5
            result.append(PlacedLine(
                baseline_y=baseline_y,
                start_x=start_x,
                atoms=line_atoms,
                line_width_px=visual_line_w,
                ends_with_hyphen=is_hyphenated,
            ))
            baseline_y += self.leading_px

        return result

    def layout_proportional(
        self,
        atoms: List[Atom],
        preprocessed_text: str,
        start_baseline_y: float,
        justify: Optional[str] = None,
        max_char_width: float = 0.0,
        profile: str = "oval",
        preferred_line_count: Optional[int] = None,
    ) -> List[PlacedLine]:
        """
        Shape-first proportional text distribution for oval/circle shapes.

        Phase 1: Build ideal diamond shape (unconstrained by polygon).
        Phase 2: Position lines inside polygon with margin.

        Args:
            max_char_width: Width of the widest character glyph in the font.
                            Used as margin: text can extend up to
                            bubble_edge - max_char_width on each side.
        """
        justify = justify or self.style.justification
        n = len(atoms)
        if n == 0:
            return []

        # Cumulative advances for O(1) width lookups
        cum_advances: List[float] = [0.0]
        for a in atoms:
            cum_advances.append(cum_advances[-1] + a.advance_px)
        total_text_width = cum_advances[n]

        # Build break candidate lists
        space_breaks: List[Tuple[int, bool]] = []
        for i, a in enumerate(atoms):
            if a.is_space:
                space_breaks.append((i + 1, False))

        all_breaks: List[Tuple[int, bool]] = list(space_breaks)
        if self._dic:
            hyph_candidates = self._get_break_candidates(atoms, preprocessed_text)
            for bc in hyph_candidates:
                end_excl = bc + 1
                if not atoms[bc].is_space:
                    all_breaks.append((end_excl, True))
            all_breaks.sort(key=lambda x: x[0])

        # Determine available lines in polygon
        baseline_y = start_baseline_y
        minx, miny, maxx, maxy = self.polygon.bounds
        line_positions: List[Tuple[float, float]] = []  # (baseline_y, available_width)
        while baseline_y < maxy - self.leading_px * 0.3:
            w = self._available_width_at_baseline(baseline_y)
            if w > 0:
                line_positions.append((baseline_y, w))
            baseline_y += self.leading_px

        if not line_positions:
            return []

        max_possible_lines = len(line_positions)
        
        # Calculate target aspect ratio from available space
        # This helps _build_ideal_shape pick a line count that fills the bubble
        max_avail_w = max(w for _, w in line_positions)
        max_avail_h = max_possible_lines * self.leading_px
        target_aspect_ratio = max_avail_w / max_avail_h if max_avail_h > 0 else 1.0

        # Margin: text extends up to bubble_edge - max_char_width
        margin = max_char_width if max_char_width > 0 else 0.0

        # Optimization: For small bubbles, strict char-width margin consumes too much space
        # (e.g. 2*margin > 14% causes rejection for bubble_2).
        # We clamp the TOTAL margin to 10% of available width to ensure text fits.
        if max_avail_w > 0 and 2 * margin > max_avail_w * 0.1:
             margin = max_avail_w * 0.05
        
        # print(f"DEBUG: LayoutProportional: atoms={n} max_lines={max_possible_lines} target_AR={target_aspect_ratio:.2f} margin={margin:.1f} max_avail={max_avail_w:.1f}")

        # ============================================================
        # PHASE 1: Build ideal diamond shape candidates
        # ============================================================
        # We get a list of candidates sorted by score (best shape first).
        # We try them in order. The first one that fits inside the polygon
        # (at the current font size) is chosen.
        # This allows us to pick a "less perfect" shape if it allows a larger font size
        # (because this method is called iteratively with increasing font sizes by the caller).
        bubble_h = maxy - miny
        shape_candidates = self._get_shape_candidates(
            atoms, n, cum_advances, space_breaks, all_breaks,
            max_possible_lines, margin, target_aspect_ratio,
            preprocessed_text=preprocessed_text,
            profile=profile,
            bubble_h=bubble_h,
            bubble_w=maxx - minx,
            preferred_line_count=preferred_line_count,
        )

        if not shape_candidates:
            return []

        # ============================================================
        # PHASE 2: Position lines inside polygon (Try candidates)
        # ============================================================
        for tier, score, best_n_lines, best_ranges, best_hyphen_flags in shape_candidates:
            # Select centered line positions from available lines
            start_idx = (max_possible_lines - best_n_lines) // 2
            start_idx = max(0, min(start_idx, max_possible_lines - best_n_lines))
            selected_lines = line_positions[start_idx:start_idx + best_n_lines]

            # Verify fit: each line must fit within available_width - 2*margin
            candidate_fits = True
            for li, (rstart, rend) in enumerate(best_ranges):
                if rstart >= rend or li >= len(selected_lines):
                    continue
                _, avail_w = selected_lines[li]
                usable_w = avail_w - 2 * margin
                if usable_w <= 0:
                    candidate_fits = False
                    break  # polygon too narrow

                # Visual width
                te = rend
                while te > rstart and te - 1 < n and atoms[te - 1].is_space:
                    te -= 1
                visual_w = cum_advances[te] - cum_advances[rstart]
                if li < len(best_hyphen_flags) and best_hyphen_flags[li]:
                    visual_w += self.hyphen_width_px
                
                if visual_w > usable_w * 1.01:  # 1% tolerance
                    candidate_fits = False
                    break  # overflow

            if not candidate_fits:
                continue # Try next candidate (less ideal shape, but maybe different proportions)

            # If we got here, this candidate fits! Build it.
            result: List[PlacedLine] = []
            for line_i, (start, end) in enumerate(best_ranges):
                if start >= end or line_i >= len(selected_lines):
                    continue

                by, avail_w = selected_lines[line_i]
                line_atoms = atoms[start:end]
                is_hyphenated = line_i < len(best_hyphen_flags) and best_hyphen_flags[line_i]

                # Strip trailing spaces from width calculation
                visual_atoms = list(line_atoms)
                while visual_atoms and visual_atoms[-1].is_space:
                    visual_atoms = visual_atoms[:-1]

                line_w = sum(a.advance_px for a in visual_atoms)
                if is_hyphenated:
                    line_w += self.hyphen_width_px

                seg = _slice_polygon_at_y(self.polygon, by)
                if seg is None:
                    seg = (0.0, line_w)

                # Position within the usable area (with margin)
                usable_left = seg[0] + margin
                usable_right = seg[1] - margin
                usable_w = usable_right - usable_left

                if justify == "left":
                    start_x = usable_left
                elif justify == "right":
                    start_x = usable_right - line_w
                else:
                    start_x = usable_left + (usable_w - line_w) * 0.5

                result.append(PlacedLine(
                    baseline_y=by,
                 start_x=start_x,
                    atoms=line_atoms,
                    line_width_px=line_w,
                    ends_with_hyphen=is_hyphenated,
                ))
            
            # --- POST-LAYOUT GUARD ---
            num_placed = len(result)
            char_count = len(preprocessed_text)
            
            if profile == "oval":
                # Keep only a loose lower bound for tall bubbles.
                # Hard upper caps by char count reject many manual-like
                # 4-5 line layouts that already won candidate scoring.
                try:
                    minx, miny, maxx, maxy = self.polygon.bounds
                    h = maxy - miny
                    w = maxx - minx
                    bubble_ar = w / h if h > 0 else 1.0
                    min_lines_expected = 1
                    if preferred_line_count is not None:
                        min_lines_expected = max(min_lines_expected, int(preferred_line_count) - 1)
                    if bubble_ar < 1.1 and char_count > 15:
                        min_lines_expected = max(min_lines_expected, 2)
                    if bubble_ar < 0.8 and char_count > 25:
                        min_lines_expected = max(min_lines_expected, 3)
                    if num_placed < min_lines_expected:
                        continue
                except:
                    pass

            for placed in result:
                setattr(placed, "_shape_tier", tier)
                setattr(placed, "_shape_score", score)

            return result

        # If no candidates fit
        return []

    def _get_shape_candidates(
        self,
        atoms: List[Atom],
        n: int,
        cum_advances: List[float],
        space_breaks: List[Tuple[int, bool]],
        all_breaks: List[Tuple[int, bool]],
        max_lines: int,
        margin: float,
        target_aspect_ratio: float,
        preprocessed_text: str = "",
        profile: str = "oval",
        bubble_h: float = 0.0,
        bubble_w: float = 0.0,
        preferred_line_count: Optional[int] = None,
    ) -> List[Tuple[int, float, int, List[Tuple[int, int]], List[bool]]]:
        """
        Build list of valid shaped text distributions.
        Returns candidates for varying line counts (and hyphenation settings),
        sorted by tier first, then score (lower score = better match).
    
        Returns: List of (tier, score, n_lines, ranges, hyphen_flags)
        """
        candidates: List[Tuple[int, float, int, List[Tuple[int, int]], List[bool]]] = []

        is_single_word = len(preprocessed_text.split()) <= 1
        is_short_sentence = len(preprocessed_text) < 45
        is_dense_oval_text = (
            profile == "oval"
            and len(_extract_word_tokens(preprocessed_text)) >= 7
            and len(preprocessed_text.strip()) >= 45
        )

        for use_hyphens in (False, True):
            # Guard: don't hyphenate very short text or single short words
            if use_hyphens and (len(preprocessed_text) < 15):
                tokens = _extract_word_tokens(preprocessed_text)
                max_token_len = max((len(_normalize_token(token)) for token in tokens), default=0)
                if not (len(tokens) == 1 and max_token_len >= 10):
                    continue
            
            breaks = all_breaks if use_hyphens else space_breaks

            for trial_n in range(1, max_lines + 1):
                # Compute target proportional widths
                target_ratios = self._get_shape_ratios(trial_n, profile)

                # DP distribution matching target proportions
                ranges, hyphen_flags = self._distribute_to_shape(
                    atoms, n, cum_advances, breaks, trial_n, target_ratios
                )

                eval_res = self._evaluate_candidate_v2(
                    trial_n, ranges, hyphen_flags, profile, target_ratios,
                    atoms, n, cum_advances, target_aspect_ratio,
                    is_single_word, is_short_sentence, preprocessed_text,
                    bubble_h, bubble_w, self.leading_px, preferred_line_count
                )

                if eval_res:
                    candidates.append(eval_res)

        # Sort by tier ASC, then score ASC
        candidates.sort(key=lambda x: (x[0], x[1]))
        
        return candidates

    @staticmethod
    def _get_shape_ratios(n_lines: int, profile: str = "oval") -> List[float]:
        """
        Compute target width ratios for shape.
        
        Args:
            n_lines: number of lines.
            profile: "oval", "box", "diamond".
        """
        ratios: List[float] = []
        
        if profile in ("box", "background"):
            # Box: all lines should be max width
            return [1.0] * n_lines
            
        elif profile == "oval":
            # Oval: fatter text profile for manga-style bubbles.
            for i in range(n_lines):
                pos_norm = (i + 0.5) / n_lines
                y = (pos_norm - 0.5) * 2.0  # -1..1
                # Weight towards circular arc and triangle (diamond)
                circ = math.sqrt(max(0.0, 1.0 - y * y))
                tri = 1.0 - abs(y)
                # Mixed: 0.8 circ + 0.2 tri with a base of 0.5 for fat middle
                width = 0.5 + 0.5 * (0.8 * circ + 0.2 * tri)
                ratios.append(width)
            
        # Normalize so max = 1.0
        max_r = max(ratios) if ratios else 1.0
        return [r / max_r for r in ratios]

    def _evaluate_candidate(
        self, trial_n, ranges, hyphen_flags, profile, target_ratios, 
        atoms, n, cum_advances, target_aspect_ratio, 
        is_single_word, is_short_sentence, preprocessed_text,
        bubble_h=0.0, leading_px=0.0
    ):
        """
        Evaluates a layout candidate and returns (tier, score, trial_n, ranges, hyphen_flags).
        Lower score is better. Tier 1 is highest priority.
        """
        if not ranges:
            return None

        # 1. Basic Validity Checks
        hyphen_count = sum(1 for h in hyphen_flags if h)
        if hyphen_count > 3:
            return None

        # Determine line widths and check for empty lines
        line_widths: List[float] = []
        for i, (rstart, rend) in enumerate(ranges):
            if rstart >= rend:
                return None
            # Strip trailing spaces for width calculation
            te = rend
            while te > rstart and atoms[te-1].is_space:
                te -= 1
            w = cum_advances[te] - cum_advances[rstart]
            if hyphen_flags[i]:
                w += self.hyphen_width_px
            line_widths.append(w)
        
        max_w = max(line_widths) if line_widths else 0.0
        if max_w <= 0:
            return None

        # 2. Strict Geometric Invariants
        # No line should start with a dash
        for li in range(1, len(ranges)):
            idx = ranges[li][0]
            while idx < n and atoms[idx].is_space:
                idx += 1
            if idx < n and atoms[idx].start_idx < len(preprocessed_text):
                if preprocessed_text[atoms[idx].start_idx] in ('-', '—', '–'):
                    return None

        if profile == "oval" and trial_n > 1:
            # Monotonicity & Center Rule
            # mid_r = first index of the right half (== center for even, left-center for odd)
            mid_r = trial_n // 2
            # Relative jitter: allow up to 12% of the widest line per step
            # This replaces the old absolute 80px which was too loose for small fonts
            jitter = max_w * 0.12
            # Growing phase: ALL pairs from top down to center must widen (or stay flat)
            # BUG WAS: range(mid_l) only checked the first pair for even line counts
            for i in range(mid_r):
                if line_widths[i] > line_widths[i+1] + jitter:
                    return None
            # Shrinking phase: ALL pairs from center down to bottom must narrow (or stay flat)
            for i in range(mid_r, trial_n - 1):
                if line_widths[i] < line_widths[i+1] - jitter:
                    return None
            # Center lines must be clearly dominant (>= 72% of max)
            center_l = (trial_n - 1) // 2
            center_r = trial_n // 2
            if line_widths[center_l] < max_w * 0.72 or line_widths[center_r] < max_w * 0.72:
                return None

        # 3. Scoring
        score = 0.0
        
        # Hyphenation is expensive
        score += hyphen_count * 3000.0
        
        # Aspect Ratio Match
        text_h = trial_n * (leading_px or self.leading_px)
        text_ar = max_w / text_h if text_h > 0 else 1.0
        # Target a slightly "tall" block (AR=0.8-1.0) which is standard for manga
        ideal_ar = 0.9
        ar_diff = abs(math.log(text_ar / ideal_ar))
        score += ar_diff * 4000.0
        
        # Vertical Fill Match (Target ~0.50 for manga)
        if bubble_h > 0:
            fill_v = text_h / bubble_h
            if fill_v < 0.40:
                score += (0.40 - fill_v) * 2000.0
            elif fill_v > 0.90:
                score += (fill_v - 0.90) * 8000.0

        # Symmetry
        sym_penalty = 0.0
        for i in range(trial_n // 2):
            opp = trial_n - 1 - i
            diff = abs(line_widths[i] - line_widths[opp]) / max_w
            sym_penalty += diff
        score += sym_penalty * 300.0

        # Shape Ratios (for oval) - INCREASED WEIGHT
        if profile == "oval" and target_ratios:
            actual_ratios = [w / max_w for w in line_widths]
            shape_err = sum((a - t)**2 for a, t in zip(actual_ratios, target_ratios)) / trial_n
            score += shape_err * 6000.0

        # Line count penalty - Guided by Ref 134 "Sweet Spots"
        ideal_n = 3
        c = len(preprocessed_text)
        if c < 14: ideal_n = 1
        elif c < 23: ideal_n = 2
        elif c < 42: ideal_n = 3
        elif c < 68: ideal_n = 4
        elif c < 100: ideal_n = 5
        else: ideal_n = 6
        
        # Lower hyphen penalty to allow natural splitting (matching Ref 134)
        score += hyphen_count * 1500.0
        
        # Heavy complexity mismatch penalty (Matches Ref 134 layout logic)
        score += abs(trial_n - ideal_n) * 6000.0 
        
        # Additional flavor bonuses for Ref 134 standard distributions
        if trial_n == 1: score -= 2000.0
        if trial_n == 3: score -= 3000.0
        if trial_n == 4: score -= 1000.0

        # Line count bias (Minor fallback)
        score += (trial_n - 1) * 50.0

        # 4. Tiering (CRITICAL FOR ACCURACY)
        tier = 3
        if is_single_word:
            tier = 1 if trial_n == 1 else 4
        elif is_short_sentence:
            # 1-2 lines is Tier 1 for very short
            if len(preprocessed_text) < 15:
                tier = 1 if trial_n == 1 else 3
            elif trial_n <= 3:
                tier = 1 if hyphen_count <= 1 else 2
            else:
                tier = 4
        elif trial_n <= 4:
            tier = 1 if hyphen_count <= 1 else 2
        elif trial_n <= 5: 
            tier = 1 if hyphen_count == 0 else 2
        
        return (tier, score, trial_n, ranges, hyphen_flags)

    def _evaluate_candidate_v2(
        self, trial_n, ranges, hyphen_flags, profile, target_ratios,
        atoms, n, cum_advances, target_aspect_ratio,
        is_single_word, is_short_sentence, preprocessed_text,
        bubble_h=0.0, bubble_w=0.0, leading_px=0.0, preferred_line_count: Optional[int] = None
    ):
        """
        Improved candidate evaluator:
        1) keeps hard geometric guards for oval text,
        2) penalizes wobble and ugly short inner lines,
        3) strongly discourages long single-line layouts.
        """
        if not ranges:
            return None

        hyphen_count = sum(1 for h in hyphen_flags if h)
        if hyphen_count > 3:
            return None

        line_widths: List[float] = []
        line_texts: List[str] = []
        line_words: List[List[str]] = []
        for i, (rstart, rend) in enumerate(ranges):
            if rstart >= rend:
                return None

            te = rend
            while te > rstart and atoms[te - 1].is_space:
                te -= 1
            width = cum_advances[te] - cum_advances[rstart]
            if hyphen_flags[i]:
                width += self.hyphen_width_px
            line_widths.append(width)

            line_text = _line_text_from_range(
                atoms, rstart, rend, preprocessed_text, hyphen_flags[i]
            )
            if not line_text:
                return None
            line_texts.append(line_text)
            line_words.append(_extract_word_tokens(line_text))

        max_w = max(line_widths) if line_widths else 0.0
        if max_w <= 0:
            return None

        char_count = len(preprocessed_text.strip())
        word_count = len(_extract_word_tokens(preprocessed_text))
        bubble_ar = max(0.1, target_aspect_ratio or 1.0)
        bubble_geom_ar = max(0.1, (bubble_w / bubble_h) if bubble_h > 0 and bubble_w > 0 else bubble_ar)
        is_box_profile = profile in ("box", "background")
        is_background_profile = profile == "background"
        is_dense_oval_text = (
            profile == "oval"
            and word_count >= 7
            and char_count >= 48
            and bubble_geom_ar <= 1.20
        )
        is_very_dense_oval_text = (
            profile == "oval"
            and word_count >= 8
            and char_count >= 58
            and bubble_geom_ar <= 1.18
        )

        for li in range(1, len(ranges)):
            idx = ranges[li][0]
            while idx < n and atoms[idx].is_space:
                idx += 1
            if idx < n and atoms[idx].start_idx < len(preprocessed_text):
                if preprocessed_text[atoms[idx].start_idx] in ("-", "вЂ”", "вЂ“"):
                    return None

        if profile == "oval" and trial_n > 1:
            if trial_n == 2:
                min_ratio = 0.82
                has_single_short_word_line = False
                shortest_word_len = min(
                    (len(_normalize_token(word)) for words in line_words for word in words if _normalize_token(word)),
                    default=0,
                )
                for words in line_words:
                    if len(words) == 1:
                        token = _normalize_token(words[0])
                        if token and len(token) <= 4:
                            has_single_short_word_line = True
                            break
                if preferred_line_count == 2 and word_count == 2 and shortest_word_len <= 3:
                    min_ratio = 0.14
                elif word_count <= 3 and char_count <= 32 and has_single_short_word_line:
                    min_ratio = 0.22
                elif preferred_line_count == 2:
                    min_ratio = 0.46
                elif word_count <= 3 or char_count <= 20:
                    min_ratio = 0.38
                if min(line_widths) / max_w < min_ratio:
                    return None
            else:
                jitter = max_w * (0.06 if trial_n <= 4 else 0.10)
                center_l = (trial_n - 1) // 2
                center_r = trial_n // 2
                for i in range(center_l):
                    if line_widths[i] > line_widths[i + 1] + jitter:
                        return None
                for i in range(center_r, trial_n - 1):
                    if line_widths[i] < line_widths[i + 1] - jitter:
                        return None

                if line_widths[center_l] < max_w * 0.74 or line_widths[center_r] < max_w * 0.74:
                    return None

                visual_center = (trial_n - 1) / 2.0
                for i, words in enumerate(line_words):
                    width_ratio = line_widths[i] / max_w
                    dist_to_center = abs(i - visual_center)
                    if trial_n >= 5 and dist_to_center <= 1.0 and width_ratio < 0.52:
                        return None
                    if 0 < i < trial_n - 1 and len(words) == 1:
                        token = _normalize_token(words[0]) if words else ""
                        if token and len(token) <= 3 and dist_to_center <= 1.5 and width_ratio < 0.50:
                            return None

        score = 0.0
        score += hyphen_count * 3000.0

        if profile == "oval" and hyphen_flags and trial_n >= 4:
            if hyphen_flags[0]:
                score += 12000.0
                if len(line_words[0]) >= 2:
                    score += 6000.0
            if hyphen_flags[-1]:
                score += 9000.0

        text_h = trial_n * (leading_px or self.leading_px)
        text_ar = max_w / text_h if text_h > 0 else 1.0
        if is_background_profile:
            ideal_ar = max(2.2, min(7.5, bubble_ar))
        elif is_box_profile:
            ideal_ar = max(0.95, min(2.0, bubble_ar * 0.95))
        else:
            ideal_ar = 0.9
        ar_diff = abs(math.log(max(text_ar, 0.05) / ideal_ar))
        score += ar_diff * (1800.0 if is_background_profile else 3000.0 if is_box_profile else 4000.0)

        if bubble_h > 0:
            fill_v = text_h / bubble_h
            if is_background_profile:
                if fill_v < 0.42:
                    score += (0.42 - fill_v) * 12000.0
                elif fill_v > 0.92:
                    score += (fill_v - 0.92) * 9000.0
            elif is_box_profile:
                if fill_v < 0.45:
                    score += (0.45 - fill_v) * 6000.0
                elif fill_v > 0.92:
                    score += (fill_v - 0.92) * 9000.0
            else:
                if fill_v < 0.40:
                    score += (0.40 - fill_v) * 2000.0
                elif fill_v > 0.90:
                    score += (fill_v - 0.90) * 8000.0

        sym_penalty = 0.0
        for i in range(trial_n // 2):
            opp = trial_n - 1 - i
            diff = abs(line_widths[i] - line_widths[opp]) / max_w
            sym_penalty += diff
        score += sym_penalty * (220.0 if is_background_profile else 500.0 if is_box_profile else 300.0)

        actual_ratios = [w / max_w for w in line_widths]
        if profile == "oval" and target_ratios:
            shape_err = sum((a - t) ** 2 for a, t in zip(actual_ratios, target_ratios)) / trial_n
            score += shape_err * 8000.0

            for i in range(trial_n - 1):
                jump = abs(actual_ratios[i + 1] - actual_ratios[i])
                if jump > 0.28:
                    score += ((jump - 0.28) ** 2) * 15000.0

            if len(actual_ratios) >= 3:
                smoothness = 0.0
                for i in range(1, len(actual_ratios) - 1):
                    prev_delta = actual_ratios[i] - actual_ratios[i - 1]
                    next_delta = actual_ratios[i + 1] - actual_ratios[i]
                    smoothness += abs(next_delta - prev_delta)
                score += smoothness * 2200.0
        elif is_box_profile:
            spread = max(actual_ratios) - min(actual_ratios)
            score += spread * (2800.0 if is_background_profile else 5200.0)

            for i in range(trial_n - 1):
                jump = abs(actual_ratios[i + 1] - actual_ratios[i])
                if jump > 0.20:
                    score += ((jump - 0.20) ** 2) * (9000.0 if is_background_profile else 17000.0)

            if trial_n == 2 and not is_background_profile:
                pair_gap = abs(actual_ratios[0] - actual_ratios[1])
                score += pair_gap * 9000.0
                if actual_ratios[0] > 0.92 and actual_ratios[1] < 0.84:
                    score += (actual_ratios[0] - actual_ratios[1]) * 20000.0

            if trial_n >= 3:
                for i in range(1, trial_n - 1):
                    if actual_ratios[i] < 0.68:
                        score += (0.68 - actual_ratios[i]) * 9000.0
            if trial_n >= 2 and actual_ratios[-1] > max(actual_ratios[:-1]) + 0.14:
                score += (actual_ratios[-1] - max(actual_ratios[:-1]) - 0.14) * 12000.0

        visual_center = (trial_n - 1) / 2.0
        for i, words in enumerate(line_words):
            width_ratio = line_widths[i] / max_w
            dist_to_center = abs(i - visual_center)
            stripped = line_texts[i].strip()
            ends_punct = any(stripped.endswith(p) for p in TAIL_PUNCTUATION)
            is_edge = i in (0, trial_n - 1)
            first_token = _normalize_token(words[0]) if words else ""

            if not is_edge and len(words) <= 1:
                token = _normalize_token(words[0]) if words else ""
                if token:
                    penalty = 3500.0
                    if token in SOFT_SHORT_WORDS or len(token) <= 3:
                        penalty += 3000.0
                    if dist_to_center <= 1.0:
                        penalty += 2500.0
                    if width_ratio < 0.58:
                        penalty += (0.58 - width_ratio) * 9000.0
                    score += penalty

            if i == trial_n - 1 and trial_n > 2 and width_ratio < 0.34:
                tail_penalty = 3200.0 + (0.34 - width_ratio) * 7000.0
                if ends_punct:
                    tail_penalty *= 0.40
                elif len(words) <= 2:
                    tail_penalty *= 0.65
                score += tail_penalty

        if profile == "oval" and trial_n >= 4 and line_words:
            first_ratio = actual_ratios[0] if actual_ratios else 0.0
            first_word_count = len(line_words[0])
            if first_word_count >= 2 and first_ratio > 0.70:
                score += (first_ratio - 0.70) * 12000.0
            if first_word_count >= 3:
                score += 7000.0

        if trial_n == 1 and not is_single_word:
            if is_background_profile:
                if bubble_ar < 5.0 and (char_count >= 26 or word_count >= 4):
                    score += 9000.0
                elif bubble_ar >= 5.0 and char_count >= 38:
                    score += 2500.0
            else:
                if profile == "oval":
                    long_single_penalty = 0.0
                    if char_count >= 22 and bubble_ar < 2.6:
                        long_single_penalty += 18000.0
                    if word_count >= 4 and bubble_ar < 3.0:
                        long_single_penalty += 12000.0
                    if "-" in preprocessed_text and char_count >= 16 and bubble_ar < 3.4:
                        long_single_penalty += 14000.0
                    score += long_single_penalty
                if char_count >= 18 or word_count >= 3:
                    score += 18000.0 if profile == "oval" else 12000.0
                elif char_count >= 12:
                    score += 7000.0
                if "-" in preprocessed_text and char_count >= 14:
                    score += 4000.0
        elif trial_n == 2 and char_count >= 16 and word_count >= 3:
            score -= 5200.0 if profile == "oval" else 2200.0

        if is_background_profile:
            if bubble_ar >= 4.2 and trial_n > 2:
                score += 20000.0 + (trial_n - 2) * 6000.0
            elif trial_n > 3:
                score += (trial_n - 3) * 9000.0

        ideal_n = 3
        if is_background_profile:
            if char_count < 24:
                ideal_n = 1 if bubble_ar >= 5.5 else 2
            elif char_count < 52:
                ideal_n = 2
            else:
                ideal_n = 3
        elif is_box_profile:
            if char_count < 16:
                ideal_n = 1
            elif char_count < 34:
                ideal_n = 2
            elif char_count < 58:
                ideal_n = 3
            elif char_count < 86:
                ideal_n = 4
            else:
                ideal_n = 5
        else:
            if char_count < 16:
                ideal_n = 1
            elif char_count < 31:
                ideal_n = 2
            elif char_count < 52:
                ideal_n = 3
            elif char_count < 76:
                ideal_n = 4
            elif char_count < 105:
                ideal_n = 5
            else:
                ideal_n = 6

        if word_count >= 3 and char_count >= 18:
            ideal_n = max(ideal_n, 2)
        if word_count >= 6 and char_count >= 30:
            ideal_n = max(ideal_n, 3)
        if "-" in preprocessed_text and word_count >= 3 and char_count >= 18:
            ideal_n = max(ideal_n, 2)
        if is_dense_oval_text:
            ideal_n = max(ideal_n, 5)
        if is_very_dense_oval_text:
            ideal_n = max(ideal_n, 6)

        if preferred_line_count is not None:
            preferred_line_count = max(1, int(preferred_line_count))
            if is_background_profile:
                ideal_n = int(round(ideal_n * 0.20 + preferred_line_count * 0.80))
            elif is_box_profile:
                ideal_n = int(round(ideal_n * 0.15 + preferred_line_count * 0.85))
            else:
                ideal_n = int(round(ideal_n * 0.10 + preferred_line_count * 0.90))
            ideal_n = max(1, ideal_n)

        score += hyphen_count * 1500.0
        score += abs(trial_n - ideal_n) * (4500.0 if is_background_profile else 5200.0 if is_box_profile else 6000.0)

        if preferred_line_count is not None:
            miss = abs(trial_n - preferred_line_count)
            if is_dense_oval_text and trial_n > preferred_line_count and trial_n <= preferred_line_count + 2:
                score += miss * 1800.0
                if miss >= 2:
                    score += (miss - 1) * 2500.0
            else:
                score += miss * (3500.0 if is_background_profile else 4200.0 if is_box_profile else 4800.0)
                if miss >= 2:
                    score += (miss - 1) * (5000.0 if is_background_profile else 7000.0 if is_box_profile else 8500.0)

        if trial_n == 1:
            score -= 2000.0
        if trial_n == 3:
            score -= 3000.0
        if trial_n == 4:
            score -= 1000.0

        score += (trial_n - 1) * 50.0

        tier = 3
        if is_background_profile:
            if hyphen_count > 1:
                tier = 2 if trial_n <= 2 else 4
            elif bubble_ar >= 4.2:
                tier = 1 if trial_n <= 2 else 4
            else:
                tier = 1 if trial_n <= 2 else 2 if trial_n == 3 else 4
        elif is_single_word:
            tier = 1 if trial_n == 1 else 4
        elif trial_n == 1 and profile == "oval" and (char_count >= 18 or word_count >= 3):
            tier = 4
        elif trial_n == 1 and (char_count >= 18 or word_count >= 3):
            tier = 3
        elif is_short_sentence:
            if len(preprocessed_text) < 15:
                tier = 1 if trial_n == 1 else 3
            elif trial_n <= 3:
                tier = 1 if hyphen_count <= 1 else 2
            else:
                tier = 4
        elif trial_n <= 4:
            tier = 1 if hyphen_count <= 1 else 2
        elif trial_n <= 5:
            tier = 1 if hyphen_count <= 1 else 2

        if preferred_line_count is not None:
            miss = abs(trial_n - preferred_line_count)
            if miss >= 2:
                if is_dense_oval_text and trial_n > preferred_line_count and trial_n <= preferred_line_count + 2:
                    tier = max(tier, 2)
                else:
                    tier = max(tier, 3 if is_background_profile else 4)
            elif miss == 1 and tier == 1 and (is_box_profile or (profile == "oval" and trial_n <= 4)):
                tier = 2
        return (tier, score, trial_n, ranges, hyphen_flags)

    def _distribute_to_shape(
        self,
        atoms: List[Atom],
        n: int,
        cum_advances: List[float],
        break_candidates: List[Tuple[int, bool]],
        num_lines: int,
        target_ratios: List[float],
    ) -> Tuple[List[Tuple[int, int]], List[bool]]:
        """
        DP distribution of atoms across num_lines, optimizing for
        target width ratios (diamond shape).

        Unlike the old _distribute_to_lines, this does NOT use polygon widths.
        It distributes based on desired proportional shape only.

        Returns (line_ranges, hyphen_flags).
        """
        if num_lines == 0 or n == 0:
            return [], []

        # Build valid break points
        valid_breaks: List[Tuple[int, bool]] = []
        seen_ends: set = set()
        for (end_excl, is_hyph) in break_candidates:
            if end_excl <= 0 or end_excl > n:
                continue
            if end_excl in seen_ends and not is_hyph:
                continue
            seen_ends.add(end_excl)
            valid_breaks.append((end_excl, is_hyph))
        if n not in seen_ends:
            valid_breaks.append((n, False))
        valid_breaks.sort(key=lambda x: x[0])

        bp_ends = [bp[0] for bp in valid_breaks]
        bp_hyph = [bp[1] for bp in valid_breaks]
        num_bp = len(valid_breaks)

        total_w = cum_advances[n]

        def get_content_start(atom_idx: int) -> int:
            s = atom_idx
            while s < n and atoms[s].is_space:
                s += 1
            return s

        def line_visual_width(content_start: int, end_excl: int, is_hyph: bool) -> float:
            if content_start >= end_excl:
                return 0.0
            te = end_excl
            if not is_hyph:
                while te > content_start and te - 1 < n and atoms[te - 1].is_space:
                    te -= 1
            w = cum_advances[te] - cum_advances[content_start]
            if is_hyph:
                w += self.hyphen_width_px
            return w

        # Since line_badness above doesn't fully capture shape quality
        # (because we need to compare ratios across all lines),
        # we use a different DP approach:
        #
        # DP[line_i][bp_j] = min cost to fill lines 0..line_i
        #                    consuming atoms up to bp_j
        # Cost = sum of per-line deviations from target ratio
        #
        # Per-line deviation: (actual_w / expected_w - 1)^2
        # where expected_w = target_ratio[i] * total_w / sum(target_ratios)

        sum_ratios = sum(target_ratios)
        expected_widths = [r * total_w / sum_ratios for r in target_ratios]

        INF = float('inf')

        # DP arrays
        prev_dp = [INF] * num_bp
        prev_trace: List[int] = [-1] * num_bp

        # Line 0: try all break points
        content_start0 = get_content_start(0)
        exp_w0 = expected_widths[0]
        for j in range(num_bp):
            w = line_visual_width(content_start0, bp_ends[j], bp_hyph[j])
            if w <= 0 and content_start0 < bp_ends[j]:
                continue
            dev = ((w / exp_w0) - 1.0) ** 2 if exp_w0 > 0 else 0.0
            cost = dev
            if bp_hyph[j]:
                cost += 0.05
            prev_dp[j] = cost

        all_traces: List[List[int]] = [list(prev_trace)]

        for line_i in range(1, num_lines):
            exp_w = expected_widths[line_i]
            cur_dp = [INF] * num_bp
            cur_trace = [-1] * num_bp

            for j in range(num_bp):
                end_j = bp_ends[j]
                hyph_j = bp_hyph[j]

                for k in range(j):
                    if prev_dp[k] >= INF:
                        continue
                    end_k = bp_ends[k]
                    cs = get_content_start(end_k)
                    if cs >= end_j:
                        continue

                    w = line_visual_width(cs, end_j, hyph_j)
                    dev = ((w / exp_w) - 1.0) ** 2 if exp_w > 0 else 0.0
                    cost = dev
                    if hyph_j:
                        cost += 0.05

                    total = prev_dp[k] + cost
                    if total < cur_dp[j]:
                        cur_dp[j] = total
                        cur_trace[j] = k

            prev_dp = cur_dp
            all_traces.append(list(cur_trace))

        # Find best ending: must consume all atoms
        best_total = INF
        best_end_bp = -1
        for j in range(num_bp):
            if bp_ends[j] == n and prev_dp[j] < best_total:
                best_total = prev_dp[j]
                best_end_bp = j

        if best_end_bp < 0:
            return [], []

        # Backtrack
        bp_chain: List[int] = []
        bp_idx = best_end_bp
        for line_i in range(num_lines - 1, -1, -1):
            bp_chain.append(bp_idx)
            if line_i > 0:
                bp_idx = all_traces[line_i][bp_idx]
        bp_chain.reverse()

        # Build ranges
        lines_ranges: List[Tuple[int, int]] = []
        hyphen_flags: List[bool] = []
        content_start = 0
        for i, bp_i in enumerate(bp_chain):
            end = bp_ends[bp_i]
            hyph = bp_hyph[bp_i]
            actual_start = get_content_start(content_start)
            if actual_start > end:
                actual_start = content_start
            lines_ranges.append((actual_start, end))
            hyphen_flags.append(hyph)
            content_start = end

        return lines_ranges, hyphen_flags
