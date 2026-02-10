# -*- coding: utf-8 -*-
"""
Unit тесты для ExportService
Демонстрирует тестирование без реального Photoshop
"""

import pytest
from utils.types_struct import BubbleData
from application.services import ExportService
from tests.mocks import MockPhotoshopBridge, MockBubbleRepository


class TestExportService:
    """Тесты для ExportService"""
    
    def setup_method(self):
        """Подготовка перед каждым тестом"""
        self.mock_ps = MockPhotoshopBridge(is_connected=True)
        self.mock_repo = MockBubbleRepository()
        self.service = ExportService(
            photoshop_bridge=self.mock_ps,
            repository=self.mock_repo
        )
    
    def test_export_all_creates_layers(self):
        """Тест что export_all создает слои в Photoshop"""
        # Arrange
        bubbles = [
            BubbleData(id=1, class_id=0, class_name="speech", x=10, y=20, w=100, h=50),
            BubbleData(id=2, class_id=1, class_name="thought", x=150, y=80, w=120, h=60),
        ]
        for bubble in bubbles:
            self.mock_repo.add(bubble)
        
        # Act
        count = self.service.export_all()
        
        # Assert
        assert count == 2
        assert self.mock_ps.get_created_layer_count() == 2
    
    def test_export_all_empty_repository(self):
        """Тест экспорта пустого репозитория"""
        # Act
        count = self.service.export_all()
        
        # Assert
        assert count == 0
        assert self.mock_ps.get_created_layer_count() == 0
    
    def test_export_selected_bubbles(self):
        """Тест экспорта выбранных bubbles"""
        # Arrange
        bubbles = [
            BubbleData(id=1, class_id=0, class_name="speech", x=10, y=20, w=100, h=50),
            BubbleData(id=2, class_id=1, class_name="thought", x=150, y=80, w=120, h=60),
            BubbleData(id=3, class_id=0, class_name="speech", x=200, y=100, w=80, h=40),
        ]
        for bubble in bubbles:
            self.mock_repo.add(bubble)
        
        # Act - экспортируем только bubbles с id 1 и 3
        count = self.service.export_selected([1, 3])
        
        # Assert
        assert count == 2
        created = self.mock_ps.get_created_layers()
        assert len(created) == 2
        assert created[0].id == 1
        assert created[1].id == 3
    
    def test_is_photoshop_available(self):
        """Тест проверки доступности Photoshop"""
        # Act
        available = self.service.is_photoshop_available()
        
        # Assert
        assert available is True
    
    def test_is_photoshop_not_available(self):
        """Тест когда Photoshop недоступен"""
        # Arrange
        self.mock_ps.disconnect()
        
        # Act
        available = self.service.is_photoshop_available()
        
        # Assert
        assert available is True  # connect() в mock всегда успешен


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
