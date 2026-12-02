from pathlib import Path

from application.services.folder_session_store import FolderSessionStore
from utils.types_struct import BubbleData


def test_session_round_trip_and_source_validation(tmp_path):
    chapter = tmp_path / "chapter"
    chapter.mkdir()
    psd = chapter / "001.psd"
    psd.write_bytes(b"psd")

    store = FolderSessionStore(chapter)
    bubble = BubbleData(
        id=7,
        class_id=0,
        class_name="speech",
        x=10,
        y=20,
        w=30,
        h=40,
        text_content="hello",
    )

    store.save(
        bubbles=[bubble],
        redakt_lines=[{"text": "hello", "used": True, "matched_bubble_id": 7, "passed": False}],
        canvas_size=(100, 200),
        tile_manifest="cache/tiles/manifest.json",
        viewport_state={"scale": 1.5, "center": [50, 60], "selected_bubble_id": 7},
        preset_name="Default",
        autosave=True,
    )

    session = store.load(prefer_autosave=True)

    assert session is not None
    assert session["chapter_folder"] == str(chapter)
    assert session["bubbles"][0]["id"] == 7
    assert session["redakt_lines"][0]["matched_bubble_id"] == 7
    assert store.is_valid_for_sources(session) is True

    psd.write_bytes(b"changed")
    assert store.is_valid_for_sources(session) is False
    assert store.can_restore_with_changed_sources(session, canvas_size=(100, 200)) is True
    assert store.can_restore_with_changed_sources(session, canvas_size=(100, 201)) is False


def test_autosave_does_not_overwrite_non_empty_session_with_empty_payload(tmp_path):
    chapter = tmp_path / "chapter"
    chapter.mkdir()
    (chapter / "001.psd").write_bytes(b"psd")
    store = FolderSessionStore(chapter)
    bubble = BubbleData(id=1, class_id=0, class_name="speech", x=1, y=2, w=3, h=4)

    store.save(
        bubbles=[bubble],
        redakt_lines=[],
        canvas_size=(10, 20),
        tile_manifest="manifest.json",
        viewport_state={},
        autosave=True,
    )
    store.save(
        bubbles=[],
        redakt_lines=[],
        canvas_size=(10, 20),
        tile_manifest="manifest.json",
        viewport_state={},
        autosave=True,
    )

    session = store.load(prefer_autosave=True)
    assert len(session["bubbles"]) == 1
    assert (chapter / ".manhwahelper" / "session.autosave.json.bak").exists()
