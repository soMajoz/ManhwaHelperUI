# -*- coding: utf-8 -*-
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


SESSION_VERSION = 1


class FolderSessionStore:
    """Sidecar session persistence for PSD folder mode."""

    def __init__(self, chapter_folder: str | Path):
        self.chapter_folder = Path(chapter_folder)
        self.meta_dir = self.chapter_folder / ".manhwahelper"
        self.session_path = self.meta_dir / "session.json"
        self.autosave_path = self.meta_dir / "session.autosave.json"

    def save(
        self,
        bubbles: Iterable[Any],
        redakt_lines: Iterable[Dict[str, Any]],
        canvas_size: tuple[int, int],
        tile_manifest: str,
        viewport_state: Dict[str, Any],
        preset_name: str = "",
        processed_flags: Optional[Dict[str, Any]] = None,
        autosave: bool = False,
        protect_non_empty: bool = True,
    ) -> Path:
        bubble_payload = [self._bubble_to_dict(bubble) for bubble in bubbles]
        payload = {
            "version": SESSION_VERSION,
            "chapter_folder": str(self.chapter_folder),
            "sources": self._snapshot_sources(),
            "canvas_size": {"width": int(canvas_size[0]), "height": int(canvas_size[1])},
            "tile_manifest": str(tile_manifest),
            "bubbles": bubble_payload,
            "redakt_lines": list(redakt_lines),
            "preset_name": str(preset_name or ""),
            "processed_flags": dict(processed_flags or {}),
            "viewport_state": dict(viewport_state or {}),
        }
        target = self.autosave_path if autosave else self.session_path
        if protect_non_empty and autosave and not bubble_payload and self._existing_has_bubbles(target):
            self._backup_existing_session(target)
            return target
        self._backup_existing_session(target)
        self._atomic_write_json(target, payload)
        return target

    def load(self, prefer_autosave: bool = True) -> Optional[Dict[str, Any]]:
        candidates = [self.autosave_path, self.session_path] if prefer_autosave else [self.session_path]
        for path in candidates:
            if not path.exists():
                continue
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
        return None

    def is_valid_for_sources(self, session: Dict[str, Any]) -> bool:
        if not session or int(session.get("version", 0)) != SESSION_VERSION:
            return False
        return session.get("sources") == self._snapshot_sources()

    def can_restore_with_changed_sources(
        self,
        session: Dict[str, Any],
        canvas_size: tuple[int, int],
    ) -> bool:
        if not session or int(session.get("version", 0)) != SESSION_VERSION:
            return False
        if not session.get("bubbles"):
            return False

        session_size = session.get("canvas_size") or {}
        if (
            int(session_size.get("width", 0)) != int(canvas_size[0])
            or int(session_size.get("height", 0)) != int(canvas_size[1])
        ):
            return False

        saved_names = [item.get("name") for item in session.get("sources", [])]
        actual_names = [item.get("name") for item in self._snapshot_sources()]
        return saved_names == actual_names

    def _snapshot_sources(self) -> list[Dict[str, Any]]:
        result = []
        if not self.chapter_folder.exists():
            return result
        for path in sorted(self.chapter_folder.iterdir(), key=lambda p: p.name.lower()):
            if path.suffix.lower() not in {".psd", ".psb"} or not path.is_file():
                continue
            stat = path.stat()
            result.append(
                {
                    "name": path.name,
                    "size": int(stat.st_size),
                    "mtime_ns": int(stat.st_mtime_ns),
                }
            )
        return result

    @staticmethod
    def _bubble_to_dict(bubble: Any) -> Dict[str, Any]:
        if hasattr(bubble, "to_dict"):
            return bubble.to_dict()
        return dict(bubble)

    @staticmethod
    def _existing_has_bubbles(path: Path) -> bool:
        if not path.exists():
            return False
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            return bool(payload.get("bubbles"))
        except (OSError, json.JSONDecodeError):
            return False

    @staticmethod
    def _backup_existing_session(path: Path) -> None:
        if not path.exists():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not payload.get("bubbles"):
                return
            backup = path.with_suffix(path.suffix + ".bak")
            backup.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except (OSError, json.JSONDecodeError):
            return

    @staticmethod
    def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
