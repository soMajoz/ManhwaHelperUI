# -*- coding: utf-8 -*-
"""
Export Subprocess Runner
Запускает экспорт в Photoshop в отдельном процессе.
При краше Photoshop/COM (0xC0000409) падает только этот процесс, не основное приложение.
Использование: python -m application.export_subprocess_runner <payload.json
Или: python -m application.export_subprocess_runner path/to/payload.json
"""

import sys
import json
import os


def main():
    # Читаем payload: {"bubbles": [...], "preset_name": "..."}
    if len(sys.argv) >= 2:
        with open(sys.argv[1], "r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        payload = json.load(sys.stdin)

    bubbles_data = payload.get("bubbles", [])
    preset_name = payload.get("preset_name") or None

    if not bubbles_data:
        print(json.dumps({"ok": False, "error": "No bubbles", "count": 0}))
        sys.exit(1)

    # Добавляем корень проекта в path
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)

    from utils.types_struct import BubbleData
    from core.repositories import InMemoryBubbleRepository
    from application.services import ExportService
    from infrastructure.photoshop import PhotoshopClientAdapter
    from utils.text_presets import PresetManager

    repo = InMemoryBubbleRepository()
    for d in bubbles_data:
        try:
            b = BubbleData.from_dict(d)
            repo.add(b)
        except Exception as e:
            print(f"[ExportRunner] Skip bubble {d.get('id')}: {e}", file=sys.stderr)

    ps_adapter = PhotoshopClientAdapter()
    preset_mgr = PresetManager()
    export_svc = ExportService(ps_adapter, repo, preset_mgr)

    try:
        count = export_svc.export_all(preset_name=preset_name)
        # Единственный stdout — JSON результат (для парсинга в основном процессе)
        print(json.dumps({"ok": True, "count": count}), flush=True)
        sys.exit(0)
    except Exception as e:
        print(json.dumps({"ok": False, "error": str(e), "count": 0}), flush=True)
        import traceback
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
