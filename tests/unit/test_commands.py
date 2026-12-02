# -*- coding: utf-8 -*-
"""
Unit тесты для Command Pattern
"""

import pytest
import sys
import types
from unittest.mock import Mock, MagicMock
from PyQt6.QtCore import QPointF

from core.commands import (
    CreateBubbleCommand,
    DeleteBubbleCommand,
    UpdateBubbleCommand,
    MoveBubbleCommand,
    ResizeBubbleCommand,
    BatchBubbleCommand
)
from utils.types_struct import BubbleData


@pytest.fixture(autouse=True)
def fake_bubble_item(monkeypatch):
    class FakeBubbleItem:
        def __init__(self, bubble_data, view=None):
            self.data = bubble_data
            self.bubble_data = bubble_data
            self.view = view

    fake_module = types.SimpleNamespace(BubbleItem=FakeBubbleItem)
    monkeypatch.setitem(sys.modules, "UI.canvas.items", fake_module)


class TestCreateBubbleCommand:
    """Тесты для CreateBubbleCommand"""
    
    def test_execute_creates_bubble(self):
        # Arrange
        canvas = Mock()
        canvas.scene = Mock()
        canvas.bubble_items = []
        
        bubble_data = BubbleData(
            id=1, class_id=0, class_name="text",
            x=100, y=100, w=200, h=50, confidence=0.9
        )
        
        command = CreateBubbleCommand(canvas, bubble_data)
        
        # Act
        command.execute()
        
        # Assert
        assert len(canvas.bubble_items) == 1
        assert command.bubble_item is not None
        canvas.scene.addItem.assert_called_once()
    
    def test_undo_removes_bubble(self):
        # Arrange
        canvas = Mock()
        canvas.scene = Mock()
        canvas.bubble_items = []
        
        bubble_data = BubbleData(
            id=1, class_id=0, class_name="text",
            x=100, y=100, w=200, h=50, confidence=0.9
        )
        
        command = CreateBubbleCommand(canvas, bubble_data)
        command.execute()
        
        # Act
        command.undo_operation()
        
        # Assert
        assert len(canvas.bubble_items) == 0
        canvas.scene.removeItem.assert_called_once()


class TestDeleteBubbleCommand:
    """Тесты для DeleteBubbleCommand"""
    
    def test_execute_deletes_bubble(self):
        # Arrange
        canvas = Mock()
        canvas.scene = Mock()
        bubble_item = Mock()
        canvas.bubble_items = [bubble_item]
        
        command = DeleteBubbleCommand(canvas, bubble_item)
        
        # Act
        command.execute()
        
        # Assert
        assert bubble_item not in canvas.bubble_items
        canvas.scene.removeItem.assert_called_once()
    
    def test_undo_restores_bubble(self):
        # Arrange
        canvas = Mock()
        canvas.scene = Mock()
        bubble_item = Mock()
        canvas.bubble_items = [bubble_item]
        
        command = DeleteBubbleCommand(canvas, bubble_item)
        command.execute()
        
        # Act
        command.undo_operation()
        
        # Assert
        assert bubble_item in canvas.bubble_items
        canvas.scene.addItem.assert_called()


class TestUpdateBubbleCommand:
    """Тесты для UpdateBubbleCommand"""
    
    def test_execute_updates_properties(self):
        # Arrange
        canvas = Mock()
        bubble_item = Mock()
        bubble_item.data = Mock(text="old text", font_size=12)
        
        new_props = {"text": "new text", "font_size": 16}
        command = UpdateBubbleCommand(canvas, bubble_item, new_props)
        
        # Act
        command.execute()
        
        # Assert
        assert bubble_item.data.text == "new text"
        assert bubble_item.data.font_size == 16
    
    def test_undo_restores_old_properties(self):
        # Arrange
        canvas = Mock()
        bubble_item = Mock()
        bubble_item.data = Mock(text="old text", font_size=12)
        
        new_props = {"text": "new text", "font_size": 16}
        command = UpdateBubbleCommand(canvas, bubble_item, new_props)
        command.execute()
        
        # Act
        command.undo_operation()
        
        # Assert
        assert bubble_item.data.text == "old text"
        assert bubble_item.data.font_size == 12


class TestMoveBubbleCommand:
    """Тесты для MoveBubbleCommand"""
    
    def test_execute_moves_bubble(self):
        # Arrange
        canvas = Mock()
        bubble_item = Mock()
        bubble_item.data = Mock(x=100, y=100)
        
        old_pos = QPointF(100, 100)
        new_pos = QPointF(200, 200)
        
        command = MoveBubbleCommand(canvas, bubble_item, old_pos, new_pos)
        
        # Act
        command.execute()
        
        # Assert
        bubble_item.setPos.assert_called_with(new_pos)
        assert bubble_item.data.x == 200
        assert bubble_item.data.y == 200
    
    def test_undo_moves_back(self):
        # Arrange
        canvas = Mock()
        bubble_item = Mock()
        bubble_item.data = Mock(x=100, y=100)
        
        old_pos = QPointF(100, 100)
        new_pos = QPointF(200, 200)
        
        command = MoveBubbleCommand(canvas, bubble_item, old_pos, new_pos)
        command.execute()
        
        # Act
        command.undo_operation()
        
        # Assert
        assert bubble_item.data.x == 100
        assert bubble_item.data.y == 100


class TestResizeBubbleCommand:
    """Тесты для ResizeBubbleCommand"""
    
    def test_execute_resizes_bubble(self):
        # Arrange
        canvas = Mock()
        bubble_item = Mock()
        bubble_item.data = Mock(width=200, height=50)
        
        old_size = (200, 50)
        new_size = (300, 100)
        
        command = ResizeBubbleCommand(canvas, bubble_item, old_size, new_size)
        
        # Act
        command.execute()
        
        # Assert
        assert bubble_item.data.width == 300
        assert bubble_item.data.height == 100
    
    def test_undo_restores_size(self):
        # Arrange
        canvas = Mock()
        bubble_item = Mock()
        bubble_item.data = Mock(width=200, height=50)
        
        old_size = (200, 50)
        new_size = (300, 100)
        
        command = ResizeBubbleCommand(canvas, bubble_item, old_size, new_size)
        command.execute()
        
        # Act
        command.undo_operation()
        
        # Assert
        assert bubble_item.data.width == 200
        assert bubble_item.data.height == 50


class TestBatchBubbleCommand:
    """Тесты для BatchBubbleCommand"""
    
    def test_execute_runs_all_commands(self):
        # Arrange
        canvas = Mock()
        canvas.scene = Mock()
        canvas.bubble_items = []
        
        batch = BatchBubbleCommand(canvas, "Batch Test")
        
        # Добавить несколько команд
        for i in range(3):
            bubble_data = BubbleData(
                id=i, class_id=0, class_name="text",
                x=100*i, y=100, w=200, h=50, confidence=0.9
            )
            batch.add_command(CreateBubbleCommand(canvas, bubble_data))
        
        # Act
        batch.execute()
        
        # Assert
        assert len(canvas.bubble_items) == 3
    
    def test_undo_reverses_all_commands(self):
        # Arrange
        canvas = Mock()
        canvas.scene = Mock()
        canvas.bubble_items = []
        
        batch = BatchBubbleCommand(canvas, "Batch Test")
        
        # Добавить команды
        for i in range(3):
            bubble_data = BubbleData(
                id=i, class_id=0, class_name="text",
                x=100*i, y=100, w=200, h=50, confidence=0.9
            )
            batch.add_command(CreateBubbleCommand(canvas, bubble_data))
        
        batch.execute()
        
        # Act
        batch.undo_operation()
        
        # Assert
        assert len(canvas.bubble_items) == 0
    
    def test_is_empty_returns_correct_value(self):
        # Arrange
        canvas = Mock()
        batch = BatchBubbleCommand(canvas)
        
        # Assert empty
        assert batch.is_empty() is True
        
        # Add command
        bubble_data = BubbleData(
            id=1, class_id=0, class_name="text",
            x=100, y=100, w=200, h=50, confidence=0.9
        )
        batch.add_command(CreateBubbleCommand(canvas, bubble_data))
        
        # Assert not empty
        assert batch.is_empty() is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
