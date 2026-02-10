from PyQt6.QtWidgets import QGraphicsView, QGraphicsScene, QGraphicsRectItem, QGraphicsPixmapItem
from PyQt6.QtGui import QPainter, QBrush, QColor, QPen, QKeySequence, QUndoStack, QPixmap, QPainterPath, QWheelEvent, \
    QImageReader
from PyQt6.QtCore import Qt, QRectF, QRect, QPoint
import os
import cv2
import numpy as np

from .consts import HANDLE_SIZE
from .enums import ToolMode
from .items import BubbleItem
from .commands import DeleteBubbleCommand, CreateBubbleCommand
from utils.image_utils import save_training_crop
from PIL import Image, ImageQt


class EditorCanvas(QGraphicsView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene = QGraphicsScene(self)
        self.scene.setBackgroundBrush(QBrush(QColor("#1E1E1E")))  # тёмный фон вместо клетки прозрачности
        self.setScene(self.scene)
        self.undo_stack = QUndoStack(self)

        self.current_tool = ToolMode.EDIT

        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        # Полная перерисовка viewport при любом обновлении — убирает «призраки» удалённых детекций при зуме
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)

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
        
        # Callbacks для синхронизации с repository (для зарефакторенной версии)
        self.on_bubble_deleted_callback = None
        self.on_bubble_created_callback = None
        # ПКМ по баблу: редактирование текста и OCR этого бабла
        self.on_bubble_edit_text_requested = None   # (bubble_id, current_text) -> None
        self.on_bubble_ocr_requested = None        # (bubble_id) -> None

    def setup_actions(self):
        self.undo_action = self.undo_stack.createUndoAction(self, "Undo")
        self.undo_action.setShortcut(QKeySequence("Ctrl+Z"))
        self.addAction(self.undo_action)

        self.redo_action = self.undo_stack.createRedoAction(self, "Redo")
        self.redo_action.setShortcut(QKeySequence("Ctrl+Shift+Z"))
        self.addAction(self.redo_action)

    def set_tool(self, mode: ToolMode):
        self.current_tool = mode

        # Сбрасываем выделение при смене инструмента
        if self.selected_bubble:
            self.selected_bubble.set_editing(False)
            self.selected_bubble.setSelected(False)
            self.selected_bubble = None
            self.reset_interactive_mode()

        # === FIX: Проверка на существование dimmer_item ===
        if self.dimmer_item is None:
            # Если диммера нет, пытаемся восстановить состояние (или просто игнорируем визуальную часть)
            self.refresh_dimmer_state()
            if self.dimmer_item is None:
                return  # Если все еще нет, выходим во избежание краша

        if mode == ToolMode.VIEW:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            # Fix: View mode now shows dimmer and allows selection (read-only)
            if self.dimmer_item: self.dimmer_item.setVisible(True)
            self.refresh_dimmer_state()
            for b in self.current_bubbles: b.set_interactive(True)

        elif mode == ToolMode.EDIT:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            if self.dimmer_item: self.dimmer_item.setVisible(True)
            self.refresh_dimmer_state()
            for b in self.current_bubbles: b.set_interactive(True)

        elif mode == ToolMode.CREATE:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.setCursor(Qt.CursorShape.CrossCursor)
            if self.dimmer_item: self.dimmer_item.setVisible(True)
            self.refresh_dimmer_state()
            for b in self.current_bubbles: b.set_interactive(False)

        elif mode == ToolMode.SNIPER:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.setCursor(Qt.CursorShape.CrossCursor)
            if self.dimmer_item: self.dimmer_item.setVisible(False)
            self.refresh_dimmer_state()
            for b in self.current_bubbles: b.set_interactive(False)

    def load_image(self, image_path):
        self.scene.clear()
        self.undo_stack.clear()
        self.current_bubbles = []
        self.selected_bubble = None
        self.current_image_path = image_path

        self.image_item = None
        self.dimmer_item = None

        # Открываем через Pillow (лениво, память не жрет)
        try:
            pil_img = Image.open(image_path)
        except Exception as e:
            print(f"[Canvas] Error opening image: {e}")
            return

        w, h = pil_img.size
        print(f"[Canvas] Loading image: {w}x{h}")

        # Лимит текстуры (безопасно 8192, чтобы работало на всех GPU)
        CHUNK_HEIGHT = 8192

        if h > CHUNK_HEIGHT:
            print(f"[Canvas] Image too tall ({h}px). Splitting into chunks...")

            y_offset = 0
            while y_offset < h:
                # Определяем высоту текущего куска
                current_chunk_h = min(h - y_offset, CHUNK_HEIGHT)

                # Вырезаем кусок (crop в Pillow ленивый и быстрый)
                box = (0, y_offset, w, y_offset + current_chunk_h)
                chunk_pil = pil_img.crop(box)

                # Конвертируем в QPixmap
                # ВАЖНО: .convert("RGBA") нужен, чтобы цвета не поехали в Qt
                qim = ImageQt.ImageQt(chunk_pil.convert("RGBA"))
                chunk_pixmap = QPixmap.fromImage(qim)

                # Добавляем на сцену
                chunk_item = QGraphicsPixmapItem(chunk_pixmap)
                chunk_item.setPos(0, y_offset)
                chunk_item.setZValue(0)
                self.scene.addItem(chunk_item)

                if self.image_item is None:
                    self.image_item = chunk_item

                y_offset += CHUNK_HEIGHT

                # Принудительно чистим память куска
                del chunk_pil
                del qim
                del chunk_pixmap

        else:
            # Обычный режим (если картинка маленькая)
            pixmap = QPixmap(image_path)
            if not pixmap.isNull():
                self.image_item = QGraphicsPixmapItem(pixmap)
                self.image_item.setZValue(0)
                self.scene.addItem(self.image_item)

        # Настраиваем сцену
        margin = 3000
        scene_rect = QRectF(0, 0, w, h)
        self.scene.setSceneRect(scene_rect.adjusted(-margin, -margin, margin, margin))

        # Диммер
        self.dimmer_item = QGraphicsRectItem(scene_rect)
        self.dimmer_item.setBrush(QBrush(QColor(0, 0, 0, 150)))
        self.dimmer_item.setPen(QPen(Qt.PenStyle.NoPen))
        self.dimmer_item.setZValue(5)
        self.dimmer_item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.scene.addItem(self.dimmer_item)

        self.set_tool(self.current_tool)

    def clear_canvas(self):
        """
        Полностью очищает canvas: изображение, баблы, состояние undo.
        Используется при переключении страниц Photoshop.
        """
        self.scene.clear()
        self.undo_stack.clear()
        self.current_bubbles = []
        self.selected_bubble = None
        self.image_item = None
        self.dimmer_item = None
        self.current_image_path = None

    def set_bubbles(self, bubbles, image_path=None):
        """
        Установить bubbles на canvas (для интеграции с ViewModel).
        Загружает изображение (если указан путь) и добавляет bubbles.
        
        Args:
            bubbles: Список BubbleData объектов
            image_path: Путь к изображению (опционально, если уже загружено)
        """
        # Загрузить / обновить изображение, если указан путь.
        # ВАЖНО: всегда перезагружаем, даже если путь тот же (temp_scan.png),
        # иначе новые сканы будут "наклеиваться" поверх старого изображения.
        if image_path:
            self.load_image(image_path)
        
        # Добавить bubbles
        if bubbles:
            self.add_boxes(bubbles)
    
    def add_boxes(self, bubbles):
        """Добавляет список баблов на сцену"""
        
        current_view_scale = self.transform().m11()
        
        for b in bubbles:
            item = BubbleItem(b, self)
            item.setZValue(10)
            self.scene.addItem(item)
            
            # Сразу применяем масштаб текста
            item.update_label_scale(current_view_scale)
            
            self.current_bubbles.append(item)
        self.refresh_dimmer_state()

    def get_bubble_global_rect(self, bubble_id: int):
        """Возвращает QRect бабла в глобальных координатах экрана (для линий к панели редакта)."""
        for item in self.current_bubbles:
            if hasattr(item, 'bubble_data') and item.bubble_data.id == bubble_id:
                r = item.mapRectToScene(item.rect())
                view_rect = self.mapFromScene(r).boundingRect()
                top_left = self.mapToGlobal(QPoint(int(view_rect.left()), int(view_rect.top())))
                return QRect(top_left.x(), top_left.y(), int(view_rect.width()), int(view_rect.height()))
        return None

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

    def delete_bubble(self, item, add_to_stack=True, save_to_dataset=True):
        """
        Удаляет детекцию с canvas
        
        Args:
            item: BubbleItem для удаления
            add_to_stack: Добавить в undo stack
            save_to_dataset: Сохранить удаленную детекцию в dataset_updates
        """
        # Автосохранение в dataset перед удалением (если включено)
        if save_to_dataset and hasattr(item, 'bubble_data'):
            try:
                from utils.dataset_utils import get_dataset_saver
                import os
                import cv2
                
                if self.current_image_path and os.path.exists(self.current_image_path):
                    saver = get_dataset_saver()
                    orig_name = os.path.splitext(os.path.basename(self.current_image_path))[0]
                    full_img = cv2.imread(self.current_image_path)
                    if full_img is not None:
                        saver.save_detection(full_img, item.bubble_data, orig_name, reason="context_menu_delete")
                        print(f"[Canvas] Saved deleted detection {item.bubble_data.id} to dataset")
            except Exception as e:
                print(f"[Canvas] Failed to save deleted detection: {e}")
        
        if add_to_stack:
            cmd = DeleteBubbleCommand(self, item)
            self.undo_stack.push(cmd)
        else:
            if item in self.current_bubbles: 
                self.current_bubbles.remove(item)
            
            # Инвалидируем область до удаления (пока item ещё в сцене), чтобы убрать «призрак» при зуме
            try:
                r = item.mapRectToScene(item.rect())
                self.scene.invalidate(r)
            except Exception:
                pass
            item.set_editing(False)
            item.setSelected(False)
            self.scene.removeItem(item)
            
            if self.selected_bubble == item:
                self.selected_bubble = None
                self.reset_interactive_mode()
            
            # Синхронизация с repository (для зарефакторенной версии)
            if hasattr(item, 'bubble_data') and self.on_bubble_deleted_callback:
                bubble_id = item.bubble_data.id
                if bubble_id is not None:
                    self.on_bubble_deleted_callback(bubble_id)
            
            self.refresh_dimmer_state()
            self.scene.update()
            self.viewport().update()

    def reset_interactive_mode(self):
        for b in self.current_bubbles:
            b.set_interactive(True)
            b.setOpacity(1.0)

    def refresh_dimmer_state(self):
        if not self.dimmer_item: return
        if self.current_tool == ToolMode.SNIPER:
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
        if self.current_tool != ToolMode.EDIT and self.current_tool != ToolMode.VIEW: return
        if self.selected_bubble == item: return

        if self.selected_bubble:
            self.selected_bubble.set_editing(False)
            self.selected_bubble.setSelected(False)
            self.reset_interactive_mode()

        self.selected_bubble = item
        self.selected_bubble.setSelected(True)
        # В режиме VIEW мы только выделяем, но не включаем режим редактирования (ручки)
        if self.current_tool == ToolMode.EDIT:
            self.selected_bubble.set_editing(True)
        else:
            # В режиме VIEW только подсвечиваем, без ручек
            self.selected_bubble.set_editing(False)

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
        
        # ФИКС: Снятие выделения при клике вне детекций
        if event.button() == Qt.MouseButton.LeftButton:
            if self.current_tool == ToolMode.EDIT or self.current_tool == ToolMode.VIEW:
                # Проверяем кликнули ли мы на какой-то элемент
                scene_pos = self.mapToScene(event.pos())
                item_at_pos = self.scene.itemAt(scene_pos, self.transform())
                
                # Если кликнули не на BubbleItem (пустое место или dimmer)
                from UI.canvas.items import BubbleItem
                if not isinstance(item_at_pos, BubbleItem) and self.selected_bubble:
                    # Снимаем выделение
                    self.selected_bubble.set_editing(False)
                    self.selected_bubble.setSelected(False)
                    self.selected_bubble = None
                    self.reset_interactive_mode()
                    self.refresh_dimmer_state()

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
                # Показываем диалог выбора типа бабла
                from UI.dialogs import ClassSelectionDialog
                dlg = ClassSelectionDialog(None)  # parent=None чтобы диалог был модальным
                if dlg.exec():
                    selected_class = dlg.get_selected_class_id()
                    cmd = CreateBubbleCommand(self, rect, selected_class)
                    self.undo_stack.push(cmd)
                # Если отменили диалог - просто не создаем бабл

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
            old_scale = self.transform().m11()
            
            if event.angleDelta().y() > 0:
                self.scale(self.zoom_factor, self.zoom_factor)
            else:
                self.scale(1 / self.zoom_factor, 1 / self.zoom_factor)
                
            new_scale = self.transform().m11()
            
            # Обновляем размер текста во всех баблах
            for bubble in self.current_bubbles:
                bubble.update_label_scale(new_scale)
            # Принудительная перерисовка после зума, чтобы не оставалось артефактов удалённых детекций
            self.viewport().update()
        else:
            super().wheelEvent(event)
