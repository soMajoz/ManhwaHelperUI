from application.services.bubble_mask_service import BubbleMaskService
from UI.dialogs.settings_dialog import AppSettings
from utils.types_struct import BubbleData


class TestBubbleMaskService:
    def setup_method(self):
        self.service = BubbleMaskService()
        self.settings = AppSettings()

    def test_square_uses_geometry_fallback(self):
        bubble = BubbleData(
            id=1,
            class_id=4,
            class_name="square",
            x=10,
            y=20,
            w=100,
            h=60,
        )

        result = self.service.build_masks_for_bubbles(
            image_path=None,
            bubbles=[bubble],
            settings=self.settings,
        )[0]

        assert result["status"] == "fallback"
        assert result["source"] == "geometry_fallback"
        assert len(result["outer_polygon"]) == 4
        assert len(result["text_safe_polygon"]) == 4
        assert result["centroid"] == {"x": 60.0, "y": 50.0}

    def test_radio_falls_back_to_regular_polygon(self):
        bubble = BubbleData(
            id=2,
            class_id=5,
            class_name="radio",
            x=0,
            y=0,
            w=120,
            h=120,
        )

        result = self.service.build_masks_for_bubbles(
            image_path=None,
            bubbles=[bubble],
            settings=self.settings,
        )[0]

        assert result["status"] == "fallback"
        assert result["source"] == "geometry_fallback"
        assert len(result["outer_polygon"]) == 8
        assert len(result["text_safe_polygon"]) >= 4

    def test_speech_without_model_returns_geometry_fallback(self):
        bubble = BubbleData(
            id=3,
            class_id=0,
            class_name="speech",
            x=100,
            y=50,
            w=140,
            h=90,
        )

        result = self.service.build_masks_for_bubbles(
            image_path=None,
            bubbles=[bubble],
            settings=self.settings,
        )[0]

        assert result["status"] == "fallback"
        assert result["source"] == "geometry_fallback"
        assert result["confidence"] < 0.8
        assert len(result["outer_polygon"]) >= 8
        assert len(result["text_safe_polygon"]) >= 8
