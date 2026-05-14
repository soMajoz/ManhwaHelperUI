import json

from UI.dialogs.settings_dialog import AppSettings
from utils.types_struct import BubbleData


class TestBubbleMaskSettings:
    def test_bubble_data_serializes_mask_fields(self):
        bubble = BubbleData(
            id=7,
            class_id=0,
            class_name="speech",
            x=10,
            y=20,
            w=120,
            h=80,
            outer_mask_polygon=[[10.0, 20.0], [130.0, 20.0], [130.0, 100.0]],
            text_safe_polygon=[[20.0, 30.0], [120.0, 30.0], [120.0, 90.0]],
            mask_confidence=0.91,
            mask_status="ok",
            mask_source="sam",
            mask_centroid={"x": 70.0, "y": 60.0},
        )

        restored = BubbleData.from_dict(bubble.to_dict())

        assert restored.outer_mask_polygon == bubble.outer_mask_polygon
        assert restored.text_safe_polygon == bubble.text_safe_polygon
        assert restored.mask_confidence == 0.91
        assert restored.mask_status == "ok"
        assert restored.mask_source == "sam"
        assert restored.mask_centroid == {"x": 70.0, "y": 60.0}

    def test_app_settings_persist_mask_defaults(self, tmp_path):
        path = tmp_path / "app_settings.json"
        settings = AppSettings(
            mask_text_inset_percent=13,
            mask_use_class_defaults=False,
            mask_speech_inset_percent=11,
            mask_thought_inset_percent=19,
            mask_screams_inset_percent=15,
            mask_radio_inset_percent=12,
            mask_square_inset_percent=9,
        )

        settings.save(str(path))
        loaded = AppSettings.load(str(path))

        assert loaded.mask_text_inset_percent == 13
        assert loaded.mask_use_class_defaults is False
        assert loaded.mask_speech_inset_percent == 11
        assert loaded.mask_thought_inset_percent == 19
        assert loaded.mask_screams_inset_percent == 15
        assert loaded.mask_radio_inset_percent == 12
        assert loaded.mask_square_inset_percent == 9

        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["mask_text_inset_percent"] == 13
        assert payload["mask_use_class_defaults"] is False
