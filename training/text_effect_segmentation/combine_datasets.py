"""Combine flattened PSD packs while retaining source-layer group metadata."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def combine_sources(
    sources: list[Path],
    output: Path,
    *,
    excluded_pages: set[str] | None = None,
    keep_excluded_pages_in_first_source: bool = False,
    deduplicate_images: bool = False,
    preserve_first_source: bool = False,
) -> dict[str, int]:
    images, masks = output / "images", output / "masks"
    images.mkdir(parents=True, exist_ok=True); masks.mkdir(parents=True, exist_ok=True)
    combined: list[dict] = []
    seen_hashes: set[str] = set()
    duplicates_skipped = excluded_skipped = 0
    for source_index, source in enumerate(sources):
        rows = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
        for row in rows:
            is_excluded_page = excluded_pages and str(row.get("psd", "")) in excluded_pages
            keep_canonical_holdout = keep_excluded_pages_in_first_source and source_index == 0
            if is_excluded_page and not keep_canonical_holdout:
                excluded_skipped += 1
                continue
            old_id = str(row["id"])
            source_image = source / "images" / f"{old_id}.png"
            source_mask = source / "masks" / f"{old_id}.png"
            if deduplicate_images:
                sample_hash = hashlib.sha256()
                sample_hash.update(source_image.read_bytes())
                sample_hash.update(b"\0mask\0")
                sample_hash.update(source_mask.read_bytes())
                digest = sample_hash.hexdigest()
                keep_primary_duplicate = preserve_first_source and source_index == 0
                if digest in seen_hashes and not keep_primary_duplicate:
                    duplicates_skipped += 1
                    continue
                seen_hashes.add(digest)
            sample_id = f"psd_{len(combined):06d}"
            shutil.copy2(source_image, images / f"{sample_id}.png")
            shutil.copy2(source_mask, masks / f"{sample_id}.png")
            combined.append({**row, "id": sample_id})
    (output / "manifest.json").write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "samples": len(combined),
        "duplicates_skipped": duplicates_skipped,
        "excluded_skipped": excluded_skipped,
    }
    (output / "dataset.json").write_text(json.dumps({
        "classes": ["background", "text", "stroke", "double_stroke", "glow"],
        "sources": [str(x) for x in sources],
        **summary,
    }, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exclude-pages-json", type=Path, default=None)
    parser.add_argument("--keep-excluded-pages-in-first-source", action="store_true")
    parser.add_argument("--deduplicate-images", action="store_true")
    parser.add_argument("--preserve-first-source", action="store_true")
    args = parser.parse_args()
    excluded_pages = None
    if args.exclude_pages_json:
        excluded_pages = set(json.loads(args.exclude_pages_json.read_text(encoding="utf-8")))
    summary = combine_sources(
        args.sources,
        args.output,
        excluded_pages=excluded_pages,
        keep_excluded_pages_in_first_source=args.keep_excluded_pages_in_first_source,
        deduplicate_images=args.deduplicate_images,
        preserve_first_source=args.preserve_first_source,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
