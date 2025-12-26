from PyQt6.QtWidgets import QGraphicsView, QGraphicsScene, QGraphicsRectItem, QGraphicsPixmapItem
from PyQt6.QtGui import QPainter, QBrush, QColor, QPen, QKeySequence, QUndoStack, QPixmap, QPainterPath, QWheelEvent
from PyQt6.QtCore import Qt, QRectF
import os
import cv2
import numpy as np

from .consts import HANDLE_SIZE
from .enums import ToolMode
from .items import BubbleItem
from .commands import DeleteBubbleCommand, CreateBubbleCommand
from utils.image_utils import save_training_crop


class EditorCanvas(QGraphicsView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        self.undo_stack = QUndoStack(self)

        self.current_tool = ToolMode.EDIT

        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)

        self.image_item = None
        self.dimmer_item = None
        self.current_bubbles = []
        self.selected_bubble = None
        self.zoom_factor = 1.15

        self.current_image_path = None
        self.setup_actions()
        self.view_press_pos = None

        self.temp_rect_item = None
        self.create_start_pos = None

    def setup_actions(self):
        self.undo_action = self.undo_stack.createUndoAction(self, "Undo")
        self.undo_action.setShortcut(QKeySequence("Ctrl+Z"))
        self.addAction(self.undo_action)

        self.redo_action = self.undo_stack.createRedoAction(self, "Redo")
        self.redo_action.setShortcut(QKeySequence("Ctrl+Shift+Z"))
        self.addAction(self.redo_action)

    def set_tool(self, mode: ToolMode):
        self.current_tool = mode
        if self.selected_bubble:
            self.selected_bubble.set_editing(False)
            self.selected_bubble.setSelected(False)
            self.selected_bubble = None
            self.reset_interactive_mode()

        if mode == ToolMode.VIEW:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            self.dimmer_item.setVisible(False)
            for b in self.current_bubbles: b.set_interactive(False)

        elif mode == ToolMode.EDIT:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            self.dimmer_item.setVisible(True)
            self.refresh_dimmer_state()
            for b in self.current_bubbles: b.set_interactive(True)

        elif mode == ToolMode.CREATE:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.setCursor(Qt.CursorShape.CrossCursor)
            self.dimmer_item.setVisible(True)
            self.refresh_dimmer_state()
            for b in self.current_bubbles: b.set_interactive(False)

        elif mode == ToolMode.SNIPER:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.setCursor(Qt.CursorShape.CrossCursor)
            self.dimmer_item.setVisible(False)
            self.refresh_dimmer_state()
            for b in self.current_bubbles: b.set_interactive(False)

    def load_image(self, image_path):
        self.scene.clear()
        self.undo_stack.clear()
        self.current_bubbles = []
        self.selected_bubble = None
        self.current_image_path = image_path

        pixmap = QPixmap(image_path)
        if pixmap.isNull(): return

        margin = 3000
        img_rect = QRectF(pixmap.rect())
        self.scene.setSceneRect(img_rect.adjusted(-margin, -margin, margin, margin))

        self.image_item = QGraphicsPixmapItem(pixmap)
        self.image_item.setZValue(0)
        self.scene.addItem(self.image_item)

        self.dimmer_item = QGraphicsRectItem(self.scene.sceneRect())
        self.dimmer_item.setBrush(QBrush(QColor(0, 0, 0, 150)))
        self.dimmer_item.setPen(QPen(Qt.PenStyle.NoPen))
        self.dimmer_item.setZValue(5)
        self.dimmer_item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.scene.addItem(self.dimmer_item)

        self.set_tool(self.current_tool)

    def add_boxes(self, bubbles):
        """Добавляет список баблов на сцену"""
        for b in bubbles:
            item = BubbleItem(b, self)
            item.setZValue(10)
            self.scene.addItem(item)
            self.current_bubbles.append(item)
        self.refresh_dimmer_state()

    # --- НОВЫЙ МЕТОД: Обновление текста бабла (для ручной правки) ---
    def update_bubble_text(self, bubble_id, text):
        """Находит бабл по ID и обновляет его текстовое поле"""
        for item in self.current_bubbles:
            if hasattr(item, 'data') and item.data.id == bubble_id:
                item.data.text_content = text
                # Если BubbleItem отображает текст, обновите его здесь
                # item.update()
                break

    # --- НОВЫЙ МЕТОД: Удаление по ID (для диалогов) ---
    def remove_bubble_by_id(self, bubble_id):
        """Безопасно удаляет бабл по ID"""
        target = None
        for item in self.current_bubbles[:]:  # ← КОПИРУЕМ СПИСОК!
            if hasattr(item, 'bubble_data') and item.bubble_data.id == bubble_id:
                target = item
                break

        if target:
            self.delete_bubble(target, add_to_stack=True)

    def delete_bubble(self, item, add_to_stack=True):
        if add_to_stack:
            cmd = DeleteBubbleCommand(self, item)
            self.undo_stack.push(cmd)
        else:
            if item in self.current_bubbles: self.current_bubbles.remove(item)
            self.scene.removeItem(item)
            if self.selected_bubble == item:
                self.selected_bubble = None
                self.reset_interactive_mode()
            self.refresh_dimmer_state()

    def reset_interactive_mode(self):
        for b in self.current_bubbles:
            b.set_interactive(True)
            b.setOpacity(1.0)

    def refresh_dimmer_state(self):
        if not self.dimmer_item: return
        if self.current_tool == ToolMode.VIEW or self.current_tool == ToolMode.SNIPER:
            self.dimmer_item.setVisible(False)
            return
        else:
            self.dimmer_item.setVisible(True)

        if self.selected_bubble:
            self.dimmer_item.setVisible(False)
            return

        final_path = QPainterPath()
        final_path.addRect(self.scene.sceneRect())

        for item in self.current_bubbles:
            if item.scene() == self.scene:
                bubble_path = QPainterPath()
                bubble_path.addRect(item.mapRectToScene(item.rect()))
                final_path = final_path.subtracted(bubble_path)

        if isinstance(self.dimmer_item, QGraphicsRectItem):
            self.scene.removeItem(self.dimmer_item)
            self.dimmer_item = self.scene.addPath(final_path)
            self.dimmer_item.setBrush(QBrush(QColor(0, 0, 0, 150)))
            self.dimmer_item.setPen(QPen(Qt.PenStyle.NoPen))
            self.dimmer_item.setZValue(5)
            self.dimmer_item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        else:
            self.dimmer_item.setPath(final_path)

    def on_item_clicked(self, item):
        if self.current_tool != ToolMode.EDIT: return
        if self.selected_bubble == item: return

        if self.selected_bubble:
            self.selected_bubble.set_editing(False)
            self.selected_bubble.setSelected(False)
            self.reset_interactive_mode()

        self.selected_bubble = item
        self.selected_bubble.setSelected(True)
        self.selected_bubble.set_editing(True)

        for b in self.current_bubbles:
            if b != item:
                b.set_interactive(False)
                b.setOpacity(0.3)

        self.refresh_dimmer_state()

    def mousePressEvent(self, event):
        if self.current_tool == ToolMode.CREATE and event.button() == Qt.MouseButton.LeftButton:
            self.create_start_pos = self.mapToScene(event.pos())
            self.temp_rect_item = QGraphicsRectItem()
            self.temp_rect_item.setPen(QPen(Qt.GlobalColor.green, 2, Qt.PenStyle.DashLine))
            self.temp_rect_item.setZValue(20)
            self.scene.addItem(self.temp_rect_item)

        self.view_press_pos = event.pos()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.current_tool == ToolMode.CREATE and self.temp_rect_item:
            curr_pos = self.mapToScene(event.pos())
            rect = QRectF(self.create_start_pos, curr_pos).normalized()
            self.temp_rect_item.setRect(rect)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.current_tool == ToolMode.SNIPER and event.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(event.pos())
            if self.current_image_path and os.path.exists(self.current_image_path):
                try:
                    save_training_crop(self.current_image_path, scene_pos.x(), scene_pos.y())
                except:
                    pass
            return

        if self.current_tool == ToolMode.CREATE and self.temp_rect_item:
            rect = self.temp_rect_item.rect()
            self.scene.removeItem(self.temp_rect_item)
            self.temp_rect_item = None
            if rect.width() > 10 and rect.height() > 10:
                cmd = CreateBubbleCommand(self, rect, 5)
                self.undo_stack.push(cmd)

        elif self.view_press_pos:
            dist = (event.pos() - self.view_press_pos).manhattanLength()
            if dist < 5:
                item = self.itemAt(event.pos())
                if not item or item == self.dimmer_item or item == self.image_item:
                    if self.selected_bubble:
                        self.selected_bubble.set_editing(False)
                        self.selected_bubble = None
                        self.reset_interactive_mode()
                        self.refresh_dimmer_state()
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent):
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            if event.angleDelta().y() > 0:
                self.scale(self.zoom_factor, self.zoom_factor)
            else:
                self.scale(1 / self.zoom_factor, 1 / self.zoom_factor)
        else:
            super().wheelEvent(event)
