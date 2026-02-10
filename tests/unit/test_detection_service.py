# -*- coding: utf-8 -*-
"""
Unit тесты для DetectionService
Демонстрирует тестируемость через Mock объекты
"""

import pytest
from utils.types_struct import BubbleData
from application.services import DetectionService
from tests.mocks import MockDetector, MockBubbleRepository


class TestDetectionService:
    """Тесты для DetectionService"""
    
    def setup_method(self):
        """Подготовка перед каждым тестом"""
        # Создаем тестовые bubbles
        self.test_bubbles = [
            BubbleData(id=1, class_id=0, class_name="speech", x=10, y=20, w=100, h=50, confidence=0.9),
            BubbleData(id=2, class_id=1, class_name="thought", x=150, y=80, w=120, h=60, confidence=0.85),
        ]
        
        # Mock зависимости
        self.mock_detector = MockDetector(return_bubbles=self.test_bubbles)
        self.mock_repository = MockBubbleRepository()
        
        # Создаем сервис с mock зависимостями
        self.service = DetectionService(
            detector=self.mock_detector,
            repository=self.mock_repository
        )
    
    def test_detect_and_store_calls_detector(self):
        """Тест что detect_and_store вызывает detector"""
        # Act
        result = self.service.detect_and_store("test_image.png")
        
        # Assert
        assert self.mock_detector.was_detect_called()
        assert self.mock_detector.get_last_image_path() == "test_image.png"
    
    def test_detect_and_store_saves_to_repository(self):
        """Тест что bubbles сохраняются в репозиторий"""
        # Act
        result = self.service.detect_and_store("test_image.png")
        
        # Assert
        assert self.mock_repository.count() == 2
        assert self.mock_repository.get_add_count() == 2
    
    def test_detect_and_store_returns_bubbles(self):
        """Тест что возвращаются обнаруженные bubbles"""
        # Act
        result = self.service.detect_and_store("test_image.png")
        
        # Assert
        assert len(result) == 2
        assert result[0].id == 1
        assert result[1].id == 2
    
    def test_get_all_detections(self):
        """Тест получения всех детекций"""
        # Arrange
        self.service.detect_and_store("test_image.png")
        
        # Act
        detections = self.service.get_all_detections()
        
        # Assert
        assert len(detections) == 2
    
    def test_clear_detections(self):
        """Тест очистки детекций"""
        # Arrange
        self.service.detect_and_store("test_image.png")
        assert self.service.get_detection_count() == 2
        
        # Act
        self.service.clear_detections()
        
        # Assert
        assert self.service.get_detection_count() == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
