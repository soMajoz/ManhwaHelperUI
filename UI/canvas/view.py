from PyQt6.QtWidgets import (
    QGraphicsView,
    QGraphicsScene,
    QGraphicsRectItem,
    QGraphicsPixmapItem,
    QGraphicsLineItem,
)
from PyQt6.QtGui import QPainter, QBrush, QColor, QPen, QKeySequence, QUndoStack, QPixmap, QPainterPath, QWheelEvent, \
    QImageReader
from PyQt6.QtCore import Qt, QRectF, QRect, QPoint, QTimer
import os
from PyQt6 import sip
import cv2
import numpy as np

from .consts import HANDLE_SIZE
from .enums import ToolMode
from .items import BubbleItem
from .commands import DeleteBubbleCommand, CreateBubbleCommand
from utils.image_utils import save_training_crop
from PIL import Image, ImageQt
from application.services.tile_manager import TileManager

# Объединённый скан главы может превышать дефолтный лимит PIL (89M px).
# Канвас работает только с доверенными файлами, поэтому ограничение снимаем.
Image.MAX_IMAGE_PIXELS = None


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
        # FIX: SmartViewportUpdate — Qt перерисовывает только изменившиеся регионы.
        # FullViewportUpdate вызывал перерисовку всего viewport при each scroll-тике, что
        # с 178 баблами + QGraphicsDropShadowEffect давало 15-секундные заморозки.
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.SmartViewportUpdate)

        self.image_item = None
        self.tile_manager = None
        self._tile_items = {}
        self._tiles_suspended = False
        self._suspend_view_state = None
        self.dimmer_item = None
        self.current_bubbles = []
        self.selected_bubble = None
        self._deleted_bubble_ids = set()
        self.zoom_factor = 1.15

        self.current_image_path = None
        self.setup_actions()
        self.view_press_pos = None

        self.temp_rect_item = None
        self.temp_horizontal_guide = None
        self.temp_vertical_guide = None
        self.create_start_pos = None

        # FIX: Дебаунс-таймер для refresh_dimmer_state.
        # Пересчёт QPainterPath с 178 субтракциями — O(N) тяжёлая операция.
        # При быстрой прокрутке/ховере она вызывалась десятки раз в секунду → заморозка 15с → краш.
        # Таймер откладывает пересчёт на 120ms после последнего вызова.
        self._dimmer_timer = QTimer(self)
        self._dimmer_timer.setSingleShot(True)
        self._dimmer_timer.setInterval(120)
        self._dimmer_timer.timeout.connect(self._do_refresh_dimmer)
        self._tile_update_timer = QTimer(self)
        self._tile_update_timer.setSingleShot(True)
        self._tile_update_timer.setInterval(40)
        self._tile_update_timer.timeout.connect(self.update_visible_tiles)
        self.horizontalScrollBar().valueChanged.connect(lambda _: self._schedule_tile_update())
        self.verticalScrollBar().valueChanged.connect(lambda _: self._schedule_tile_update())
        
        # ID-based tracking for surgical updates (0xC0000005 Fix)
        # Mapping: {bubble_id: BubbleItem}
        self._bubble_items = {}
        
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
        self.clear_current_selection()
        self._clear_create_preview()

        # === FIX: Проверка на существование dimmer_item ===
        if self.dimmer_item is None:
            # Если диммера нет, пытаемся восстановить состояние (или просто игнорируем визуальную часть)
            self.refresh_dimmer_state()
            if self.dimmer_item is None:
                return  # Если все еще нет, выходим во избежание краша

        if mode == ToolMode.VIEW:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            # Fix: View mode now shows dimmer and allows selection (read-only)
            if self.dimmer_item: self.dimmer_item.setVisible(False)
            self.refresh_dimmer_state()
            for b in self.current_bubbles:
                if not sip.isdeleted(b):
                    b.set_interactive(True)

        elif mode == ToolMode.EDIT:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            if self.dimmer_item: self.dimmer_item.setVisible(True)
            self.refresh_dimmer_state()
            for b in self.current_bubbles:
                if not sip.isdeleted(b):
                    b.set_interactive(True)

        elif mode == ToolMode.CREATE:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.setCursor(Qt.CursorShape.CrossCursor)
            if self.dimmer_item: self.dimmer_item.setVisible(False)
            self.refresh_dimmer_state()
            for b in self.current_bubbles:
                if not sip.isdeleted(b):
                    b.set_interactive(False)

        elif mode == ToolMode.SNIPER:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.setCursor(Qt.CursorShape.CrossCursor)
            if self.dimmer_item: self.dimmer_item.setVisible(False)
            self.refresh_dimmer_state()
            for b in self.current_bubbles:
                if not sip.isdeleted(b):
                    b.set_interactive(False)

    def load_image(self, image_path):
        self.scene.clear()
        self.undo_stack.clear()
        self.current_bubbles = []
        self.selected_bubble = None
        self._deleted_bubble_ids = set()
        self.current_image_path = image_path
        self.tile_manager = None
        self._tile_items = {}
        self._tiles_suspended = False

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
        self._reset_view_to_loaded_image(scene_rect)

    def load_tiled_image(self, manifest_path: str, image_path: str = None):
        """Load a huge chapter image through lazy vertical tiles."""
        self.scene.clear()
        self.undo_stack.clear()
        self.current_bubbles = []
        self._bubble_items = {}
        self.selected_bubble = None
        self._deleted_bubble_ids = set()
        self.current_image_path = image_path or manifest_path
        self.image_item = None
        self.dimmer_item = None
        self._tile_items = {}
        self._tiles_suspended = False
        self.tile_manager = TileManager.load(manifest_path)

        scene_rect = QRectF(0, 0, self.tile_manager.width, self.tile_manager.height)
        margin = 3000
        self.scene.setSceneRect(scene_rect.adjusted(-margin, -margin, margin, margin))

        self.dimmer_item = QGraphicsRectItem(scene_rect)
        self.dimmer_item.setBrush(QBrush(QColor(0, 0, 0, 150)))
        self.dimmer_item.setPen(QPen(Qt.PenStyle.NoPen))
        self.dimmer_item.setZValue(5)
        self.dimmer_item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.scene.addItem(self.dimmer_item)

        self.set_tool(self.current_tool)
        self._reset_view_to_loaded_image(scene_rect)
        self.update_visible_tiles()

    def _schedule_tile_update(self):
        if self.tile_manager and not self._tiles_suspended:
            self._tile_update_timer.start()

    def _viewport_scene_rect_tuple(self):
        rect = self.mapToScene(self.viewport().rect()).boundingRect()
        return (rect.x(), rect.y(), rect.width(), rect.height())

    def update_visible_tiles(self):
        if not self.tile_manager or self._tiles_suspended:
            return
        view_scale = max(0.0001, float(self.transform().m11()))
        view_rect = self._viewport_scene_rect_tuple()
        required_tiles = self.tile_manager.tiles_for_view(
            view_rect,
            view_scale=view_scale,
            preload_ratio=1.0,
        )
        required_keys = {(tile.lod, tile.index) for tile in required_tiles}
        keep_keys = {
            (tile.lod, tile.index)
            for tile in self.tile_manager.tiles_for_view(
                view_rect,
                view_scale=view_scale,
                preload_ratio=2.0,
            )
        }

        for key, item in list(self._tile_items.items()):
            if key not in keep_keys:
                try:
                    self.scene.removeItem(item)
                except Exception:
                    pass
                del self._tile_items[key]

        for tile in required_tiles:
            key = (tile.lod, tile.index)
            if key in self._tile_items:
                continue
            pixmap = QPixmap(tile.path)
            if pixmap.isNull():
                continue
            item = QGraphicsPixmapItem(pixmap)
            item.setPos(0, tile.global_y_start)
            if tile.scale > 0:
                item.setScale(1.0 / tile.scale)
            item.setZValue(0)
            self.scene.addItem(item)
            self._tile_items[key] = item

        self.viewport().update()

    def suspend_tiles(self, reason: str = ""):
        """Unload all tile pixmaps while heavy operations run."""
        if not self.tile_manager or self._tiles_suspended:
            return
        center = self.mapToScene(self.viewport().rect().center())
        selected_id = (
            self.selected_bubble.bubble_data.id
            if self.selected_bubble is not None and hasattr(self.selected_bubble, "bubble_data")
            else None
        )
        self._suspend_view_state = {
            "transform": self.transform(),
            "center": center,
            "selected_bubble_id": selected_id,
        }
        self._tiles_suspended = True
        self._tile_update_timer.stop()
        for item in list(self._tile_items.values()):
            try:
                self.scene.removeItem(item)
            except Exception:
                pass
        self._tile_items = {}
        self.viewport().update()

    def resume_tiles(self):
        """Restore visible tile pixmaps after a heavy operation."""
        if not self.tile_manager:
            return
        self._tiles_suspended = False
        state = self._suspend_view_state or {}
        if state.get("transform") is not None:
            self.setTransform(state["transform"])
        if state.get("center") is not None:
            self.centerOn(state["center"])
        self.update_visible_tiles()
        selected_id = state.get("selected_bubble_id")
        if selected_id is not None:
            for item in self.current_bubbles:
                if hasattr(item, "bubble_data") and item.bubble_data.id == selected_id:
                    self.selected_bubble = item
                    item.setSelected(True)
                    break
        self._suspend_view_state = None

    def load_preview_from_path(self, image_path: str):
        """
        Fast load of a preview image (no chunking, just display).
        Does NOT clear bubbles or undo stack (assuming ViewModel handles that).
        """
        if not os.path.exists(image_path):
            return

        # 1. Load Pixmap
        pixmap = QPixmap(image_path)
        if pixmap.isNull():
            return

        # 2. Add to scene if not already there or replace existing
        if self.image_item:
            self.scene.removeItem(self.image_item)
            self.image_item = None
            
        self.image_item = QGraphicsPixmapItem(pixmap)
        self.image_item.setZValue(0)
        self.scene.addItem(self.image_item)
        
        # 3. Update scene rect to match preview size
        w = pixmap.width()
        h = pixmap.height()
        
        margin = 3000
        scene_rect = QRectF(0, 0, w, h)
        self.scene.setSceneRect(scene_rect.adjusted(-margin, -margin, margin, margin))
        
        # 4. Update dimmer
        if self.dimmer_item:
            self.dimmer_item.setRect(scene_rect)
            self.refresh_dimmer_state()
            
        # 5. Reset camera to fit
        self._reset_view_to_loaded_image(scene_rect)

    def _reset_view_to_loaded_image(self, image_rect: QRectF):
        """Reset view transform/scroll so a newly loaded image is immediately visible."""
        if image_rect.isNull() or image_rect.isEmpty():
            return

        # Drop stale zoom/pan from previous document before fitting the new one.
        self.resetTransform()
        self.centerOn(image_rect.center())
        self.fitInView(image_rect, Qt.AspectRatioMode.KeepAspectRatio)
        self.viewport().update()

    def clear_canvas(self):
        """
        Полностью очищает canvas: изображение, баблы, состояние undo.
        Используется при переключении страниц Photoshop.
        """
        self.scene.clear()
        self.undo_stack.clear()
        self.current_bubbles = []
        self._bubble_items = {}
        self.selected_bubble = None
        self._deleted_bubble_ids = set()
        self.image_item = None
        self.tile_manager = None
        self._tile_items = {}
        self._tiles_suspended = False
        self.dimmer_item = None
        self.current_image_path = None

    def clear_bubbles_only(self):
        """
        Убрать только баблы со сцены, оставив изображение нетронутым.
        Используется в PSD Folder Mode: изображение огромное и не нужно перезагружать.
        """
        file_debug_log = None
        try:
            from utils.debug_log import debug_log as file_debug_log
        except Exception:
            pass
        if file_debug_log is not None:
            try:
                file_debug_log(
                    "Canvas.clear_bubbles_only",
                    f"entry current_bubbles={len(self.current_bubbles)}"
                )
            except Exception:
                pass

        # FIX (0xC0000005): Сначала очищаем списки в Python
        old_bubbles = self.current_bubbles[:]
        self.current_bubbles = []
        self._bubble_items = {}
        self.selected_bubble = None
        self._deleted_bubble_ids = set()
        
        for item in old_bubbles:
            if not sip.isdeleted(item):
                self.scene.removeItem(item)
            
        self.undo_stack.clear()
        if self.dimmer_item:
            self.dimmer_item.setVisible(False)

        if file_debug_log is not None:
            try:
                file_debug_log(
                    "Canvas.clear_bubbles_only",
                    "exit current_bubbles=0"
                )
            except Exception:
                pass

    def set_bubbles(self, bubbles, image_path=None):
        """
        Установить bubbles на canvas (для интеграции с ViewModel).
        Загружает изображение (если указан путь) и синхронизирует bubbles.
        """
        if image_path:
            self.load_image(image_path)
        
        # Хирургическая синхронизация (0xC0000005 Fix)
        # Вместо clear() + add(), обновляем только то, что изменилось.
        self.sync_bubbles(bubbles)

    def sync_bubbles(self, bubbles):
        """Хирургическое обновление баблов на сцене."""
        file_debug_log = None
        try:
            from utils.debug_log import debug_log as file_debug_log
        except Exception:
            pass
            
        current_view_scale = self.transform().m11()
        new_bubbles_data = {
            b.id: b
            for b in bubbles
            if getattr(b, "id", None) not in self._deleted_bubble_ids
        }
        
        old_ids = set(self._bubble_items.keys())
        new_ids = set(new_bubbles_data.keys())
        
        # 1. Удаление (те, что были, но их нет в новом списке)
        removed_ids = old_ids - new_ids
        for rid in removed_ids:
            item = self._bubble_items.pop(rid)
            if item in self.current_bubbles:
                self.current_bubbles.remove(item)
            if not sip.isdeleted(item):
                self.invalidate_item_region(item, force_repaint=True)
                self.prepare_item_for_removal(item)
                self.scene.removeItem(item)
                self.invalidate_item_region(item, force_repaint=True)
            # Python GC удалит объект item
            
        # 2. Обновление (те, что остались)
        updated_ids = old_ids & new_ids
        for uid in updated_ids:
            item = self._bubble_items[uid]
            if not sip.isdeleted(item):
                item.update_data(new_bubbles_data[uid])
                
        # 3. Добавление (новые)
        added_ids = new_ids - old_ids
        for aid in added_ids:
            b_data = new_bubbles_data[aid]
            item = BubbleItem(b_data, self)
            item.setZValue(10)
            self.scene.addItem(item)
            item.update_label_scale(current_view_scale)
            
            self._bubble_items[aid] = item
            self.current_bubbles.append(item)
            
        self.refresh_dimmer_state(immediate=True)
        
        if file_debug_log:
            skipped = len({getattr(b, "id", None) for b in bubbles} & self._deleted_bubble_ids)
            file_debug_log(
                "Canvas.sync_bubbles",
                f"Sync: -{len(removed_ids)} ~{len(updated_ids)} +{len(added_ids)} skipped_deleted={skipped}"
            )

    def _mark_bubble_deleted(self, bubble_id):
        if bubble_id is not None:
            self._deleted_bubble_ids.add(bubble_id)

    def _unmark_bubble_deleted(self, bubble_id):
        if bubble_id is not None:
            self._deleted_bubble_ids.discard(bubble_id)

    def clear_deleted_bubble_tombstones(self):
        self._deleted_bubble_ids.clear()

    def item_scene_update_rect(self, item) -> QRectF:
        try:
            local_rect = item.boundingRect().united(item.childrenBoundingRect())
            scene_rect = item.mapRectToScene(local_rect)
        except Exception:
            try:
                scene_rect = item.sceneBoundingRect()
            except Exception:
                scene_rect = QRectF()
        scale = max(0.01, float(self.transform().m11()))
        padding = max(64.0, 32.0 / scale)
        return scene_rect.adjusted(-padding, -padding, padding, padding)

    def invalidate_item_region(self, item, force_repaint: bool = False):
        rect = self.item_scene_update_rect(item)
        if rect.isNull() or rect.isEmpty():
            return
        try:
            self.scene.invalidate(rect, QGraphicsScene.SceneLayer.AllLayers)
        except Exception:
            self.scene.invalidate(rect)
        self.scene.update(rect)
        view_rect = self.mapFromScene(rect).boundingRect().adjusted(-8, -8, 8, 8)
        self.viewport().update(view_rect)
        if force_repaint:
            self.scene.update()
            self.viewport().update()
            self.viewport().repaint()

    def prepare_item_for_removal(self, item):
        try:
            item.set_editing(False)
            item.setSelected(False)
            self.scene.clearSelection()
            item.setAcceptHoverEvents(False)
            item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            item.setGraphicsEffect(None)
            item.setVisible(False)
            if hasattr(item, "label_item"):
                item.label_item.setVisible(False)
                item.label_item.setGraphicsEffect(None)
            if hasattr(item, "handles"):
                for handle in item.handles.values():
                    handle.setVisible(False)
        except Exception:
            pass

    def add_boxes(self, bubbles):
        """
        Добавляет список баблов на сцену.
        Теперь использует sync_bubbles для поддержания консистентности.
        """
        all_bubbles = []
        # Собираем текущие данные
        for item in self.current_bubbles:
            if not sip.isdeleted(item) and hasattr(item, 'bubble_data'):
                all_bubbles.append(item.bubble_data)
        
        # Добавляем новые
        all_bubbles.extend(bubbles)
        self.sync_bubbles(all_bubbles)
    

    def get_bubble_global_rect(self, bubble_id: int):
        """Возвращает QRect бабла в глобальных координатах экрана (для линий к панели редакта)."""
        for item in self.current_bubbles:
            if hasattr(item, 'bubble_data') and item.bubble_data.id == bubble_id:
                # FIX (0xC0000005): Проверяем, что элемент всё ещё на сцене и не удалён в C++, 
                # чтобы не крашиться при попытке получить rect() удалённого элемента.
                if sip.isdeleted(item):
                    continue
                if item.scene() != self.scene:
                    continue
                try:
                    r = item.mapRectToScene(item.rect())
                    view_rect = self.mapFromScene(r).boundingRect()
                    top_left = self.mapToGlobal(QPoint(int(view_rect.left()), int(view_rect.top())))
                    return QRect(top_left.x(), top_left.y(), int(view_rect.width()), int(view_rect.height()))
                except (RuntimeError, AttributeError):
                    # C++ object can be deleted or access failed
                    return None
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
                try:
                    from utils.debug_log import debug_log
                except Exception:
                    debug_log = None
                
                if self.current_image_path and os.path.exists(self.current_image_path):
                    saver = get_dataset_saver()
                    orig_name = os.path.splitext(os.path.basename(self.current_image_path))[0]
                    if self.tile_manager is not None:
                        saver.save_detection_from_tile_manager_async(
                            self.tile_manager,
                            item.bubble_data,
                            orig_name,
                            reason="context_menu_delete",
                        )
                    else:
                        saver.save_detection_from_path_async(
                            self.current_image_path,
                            item.bubble_data,
                            orig_name,
                            reason="context_menu_delete",
                        )
                    print(f"[Canvas] Queued deleted detection {item.bubble_data.id} for dataset save")
                    if debug_log is not None:
                        try:
                            b = item.bubble_data
                            debug_log(
                                "Canvas.delete_bubble",
                                f"queued_to_dataset id={getattr(b, 'id', None)} class={getattr(b, 'class_name', '?')} "
                                f"rect=({getattr(b, 'x', '?')},{getattr(b, 'y', '?')},"
                                f"{getattr(b, 'w', '?')},{getattr(b, 'h', '?')}) "
                                f"image={self.current_image_path}"
                            )
                        except Exception:
                            pass
            except Exception as e:
                print(f"[Canvas] Failed to save deleted detection: {e}")
        
        if add_to_stack:
            cmd = DeleteBubbleCommand(self, item)
            self.undo_stack.push(cmd)
        else:
            if item in self.current_bubbles: 
                self.current_bubbles.remove(item)
            
            if hasattr(item, 'bubble_data'):
                bid = item.bubble_data.id
                self._mark_bubble_deleted(bid)
                if bid in self._bubble_items:
                    del self._bubble_items[bid]
            
            # Инвалидируем область до удаления (пока item ещё в сцене), чтобы убрать «призрак» при зуме
            try:
                self.invalidate_item_region(item, force_repaint=True)
            except Exception:
                pass
            self.prepare_item_for_removal(item)
            self.scene.removeItem(item)
            self.invalidate_item_region(item, force_repaint=True)
            
            if self.selected_bubble == item:
                self.selected_bubble = None
                self.reset_interactive_mode()
            
            # Синхронизация с repository (для зарефакторенной версии)
            if hasattr(item, 'bubble_data') and self.on_bubble_deleted_callback:
                bubble_id = item.bubble_data.id
                if bubble_id is not None:
                    self.on_bubble_deleted_callback(bubble_id)
            
            self.refresh_dimmer_state(immediate=True)
            self.scene.update()
            self.viewport().update()

    def reset_interactive_mode(self):
        for b in self.current_bubbles:
            if not sip.isdeleted(b):
                b.set_interactive(True)
                b.setOpacity(1.0)

    def refresh_dimmer_state(self, immediate: bool = False):
        """Запланировать обновление диммера.

        FIX (заморозка + краш): дебаунс 120ms предотвращает O(N)
        пересчёт при быстром hover/scroll.

        Args:
            immediate: если True — пересчитать сорцу. Использовать
            при удалении/добавлении бабла, чтобы не было призраков.
        """
        if not self.dimmer_item:
            return
        if immediate:
            self._dimmer_timer.stop()
            self._do_refresh_dimmer()
        else:
            self._dimmer_timer.start()

    def _do_refresh_dimmer(self):
        """Обновление состояния диммера.

        FIX (0xC0000005): использует OddEvenFill вместо subtracted().
        - subtracted() × N = экспоненциальный рост сложности пути → краш
        - addRect() × N + OddEvenFill = O(N) сегментов, никаких boolean operations.
          OddEvenFill: область покрытая чётным числом контуров = прозрачная.
          Внешний rect (сцена) + bubble rect = 2 слоя = прозрачно (дыра в диммере).
          Только внешний rect = 1 слой = залито цветом (диммер).
        """
        if not self.dimmer_item:
            return
        if self.current_tool == ToolMode.SNIPER or self.current_tool == ToolMode.CREATE:
            self.dimmer_item.setVisible(False)
            return
        else:
            self.dimmer_item.setVisible(True)

        if self.selected_bubble:
            self.dimmer_item.setVisible(False)
            return

        # Подход: собираем все баблы в один path (WindingFill = настоящий union),
        # затем ONE вызов subtracted() — в отличие от оригинального N вызовов.
        # Сложность: O(N) вершин в bubble_union, O(1) boolean операций.
        # scene_path всегда простой rect → единственный subtracted() O(N).
        bubble_union = QPainterPath()
        bubble_union.setFillRule(Qt.FillRule.WindingFill)  # правильный union для перекрытий
        for item in self.current_bubbles:
            if not sip.isdeleted(item) and item.scene() == self.scene:
                bubble_union.addRect(item.mapRectToScene(item.boundingRect()))

        scene_path = QPainterPath()
        scene_path.addRect(self.scene.sceneRect())
        final_path = scene_path.subtracted(bubble_union)  # ОДИН вызов, не N

        if isinstance(self.dimmer_item, QGraphicsRectItem):
            # Первый запуск: заменяем QGraphicsRectItem на QGraphicsPathItem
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
            if not sip.isdeleted(b) and b != item:
                b.set_interactive(False)
                b.setOpacity(0.3)

        self.refresh_dimmer_state()

    def clear_current_selection(self):
        """Снять текущее выделение bubble и вернуть сцену в обычный режим."""
        if not self.selected_bubble:
            return
        self.selected_bubble.set_editing(False)
        self.selected_bubble.setSelected(False)
        self.selected_bubble = None
        self.reset_interactive_mode()
        self.refresh_dimmer_state()

    def _clear_create_preview(self):
        for attr in ("temp_rect_item", "temp_horizontal_guide", "temp_vertical_guide"):
            item = getattr(self, attr, None)
            if item is None:
                continue
            try:
                self.scene.removeItem(item)
            except Exception:
                pass
            setattr(self, attr, None)

    def _update_create_guides(self, scene_pos):
        scene_rect = self.scene.sceneRect()
        if self.temp_horizontal_guide is None:
            pen = QPen(QColor("#6EE7B7"), 1, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            self.temp_horizontal_guide = QGraphicsLineItem()
            self.temp_horizontal_guide.setPen(pen)
            self.temp_horizontal_guide.setZValue(19)
            self.scene.addItem(self.temp_horizontal_guide)
        if self.temp_vertical_guide is None:
            pen = QPen(QColor("#6EE7B7"), 1, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            self.temp_vertical_guide = QGraphicsLineItem()
            self.temp_vertical_guide.setPen(pen)
            self.temp_vertical_guide.setZValue(19)
            self.scene.addItem(self.temp_vertical_guide)

        self.temp_horizontal_guide.setLine(
            scene_rect.left(),
            scene_pos.y(),
            scene_rect.right(),
            scene_pos.y(),
        )
        self.temp_vertical_guide.setLine(
            scene_pos.x(),
            scene_rect.top(),
            scene_pos.x(),
            scene_rect.bottom(),
        )

    def mousePressEvent(self, event):
        if self.current_tool == ToolMode.CREATE and event.button() == Qt.MouseButton.LeftButton:
            self.create_start_pos = self.mapToScene(event.pos())
            self.temp_rect_item = QGraphicsRectItem()
            rect_pen = QPen(QColor("#34D399"), 2, Qt.PenStyle.DashLine)
            rect_pen.setCosmetic(True)
            self.temp_rect_item.setPen(rect_pen)
            self.temp_rect_item.setZValue(20)
            self.scene.addItem(self.temp_rect_item)
            self._update_create_guides(self.create_start_pos)
        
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
                    self.clear_current_selection()

        self.view_press_pos = event.pos()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.current_tool == ToolMode.CREATE and self.temp_rect_item:
            curr_pos = self.mapToScene(event.pos())
            rect = QRectF(self.create_start_pos, curr_pos).normalized()
            self.temp_rect_item.setRect(rect)
            self._update_create_guides(curr_pos)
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
            self._clear_create_preview()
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
                    self.clear_current_selection()
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent):
        """
        Обработка колесика мыши:
          - Ctrl + колесо: зум
          - Без Ctrl: скролл.
        Добавлен подробный лог в export_debug.log, чтобы отследить причины нативных падений (0xC0000005)
        при работе с очень длинными изображениями.
        """
        # Ленивая загрузка логгера, чтобы избежать жёстких зависимостей.
        file_debug_log = None
        try:
            from utils.debug_log import debug_log as file_debug_log  # type: ignore
        except Exception:
            pass

        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            old_scale = self.transform().m11()

            if event.angleDelta().y() > 0:
                self.scale(self.zoom_factor, self.zoom_factor)
            else:
                self.scale(1 / self.zoom_factor, 1 / self.zoom_factor)

            new_scale = self.transform().m11()

            # Обновляем размер текста во всех баблах
            for bubble in self.current_bubbles:
                if not sip.isdeleted(bubble):
                    bubble.update_label_scale(new_scale)
            # Принудительная перерисовка после зума, чтобы не оставалось артефактов удалённых детекций
            self.update_visible_tiles()
            self.viewport().update()

            if file_debug_log is not None:
                try:
                    file_debug_log(
                        "Canvas.wheelEvent.zoom",
                        f"old_scale={old_scale:.4f} new_scale={new_scale:.4f} "
                        f"angleDeltaY={event.angleDelta().y()} bubbles={len(self.current_bubbles)}"
                    )
                except Exception:
                    pass
        else:
            # Скролл: логируем смещение вертикального/горизонтального скроллбаров
            vb = self.verticalScrollBar()
            hb = self.horizontalScrollBar()
            old_v, old_h = vb.value(), hb.value()

            super().wheelEvent(event)

            new_v, new_h = vb.value(), hb.value()

            if file_debug_log is not None:
                try:
                    file_debug_log(
                        "Canvas.wheelEvent.scroll",
                        f"old_v={old_v} new_v={new_v} old_h={old_h} new_h={new_h} "
                        f"angleDeltaY={event.angleDelta().y()} bubbles={len(self.current_bubbles)}"
                    )
                except Exception:
                    pass

        self._schedule_tile_update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._schedule_tile_update()
