from PyQt6.QtWidgets import QGraphicsRectItem, QGraphicsItem, QGraphicsSimpleTextItem, QGraphicsDropShadowEffect, QMenu
from PyQt6.QtGui import QPen, QColor, QFont, QBrush, QAction, QPainter, QPolygonF
from PyQt6.QtCore import Qt, QPointF

from .consts import CLASS_COLORS, CLASS_NAMES, HANDLE_SIZE, SCREEN_HIT_MARGIN
from .enums import ToolMode
from .commands import TransformCommand, ChangeClassCommand


class BubbleItem(QGraphicsRectItem):
    def __init__(self, bubble, view):
        super().__init__(bubble.x, bubble.y, bubble.w, bubble.h)
        self.view = view
        self.bubble_data = bubble
        self.cls_id = int(bubble.class_id)

        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        self.setAcceptHoverEvents(True)

        # Визуальные компоненты
        self._setup_label()
        self.set_class(self.cls_id)

        self.handles = {}
        self.create_visual_handles()

        # Состояние перетаскивания
        self.is_resizing = False
        self.resize_handle = None
        self.start_rect = None
        self.start_mouse_pos = None

    def update_data(self, new_data):
        """
        Хирургическое обновление данных бабла без пересоздания объекта.
        Fix (0xC0000005): не трогаем C++ объект, если не нужно.
        """
        current_data = self.bubble_data
        changed_geom = (current_data.x != new_data.x or
                        current_data.y != new_data.y or
                        current_data.w != new_data.w or
                        current_data.h != new_data.h)

        changed_class = (self.cls_id != new_data.class_id)
        changed_text = (current_data.text_content != new_data.text_content or
                        current_data.confidence != new_data.confidence)
        changed_mask = (
            current_data.outer_mask_polygon != new_data.outer_mask_polygon or
            current_data.text_safe_polygon != new_data.text_safe_polygon or
            current_data.mask_status != new_data.mask_status or
            current_data.mask_source != new_data.mask_source or
            current_data.mask_confidence != new_data.mask_confidence or
            current_data.mask_centroid != new_data.mask_centroid
        )
        self.bubble_data = new_data

        if changed_geom:
            self.prepareGeometryChange()
            self.setRect(new_data.x, new_data.y, new_data.w, new_data.h)
            self.update_visual_handles_pos()
            self.update_label_pos()

        if changed_class:
            self.set_class(int(new_data.class_id))
        else:
            self.cls_id = int(new_data.class_id)

        if changed_text:
            name = CLASS_NAMES.get(self.cls_id, str(self.cls_id))
            self.label_item.setText(f"{name} {self.bubble_data.confidence:.2f}")

        if changed_geom or changed_class or changed_text or changed_mask:
            self.update()

    def paint(self, painter, option, widget=None):
        super().paint(painter, option, widget)

        rect = self.rect()
        if rect.width() < 10 or rect.height() < 10:
            return

        cross_size = max(6.0, min(rect.width(), rect.height()) * 0.12)
        center = rect.center()
        cross_pen = QPen(self.pen().color().lighter(170), 1)
        cross_pen.setCosmetic(True)

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setPen(cross_pen)
        painter.drawLine(
            int(center.x() - cross_size),
            int(center.y()),
            int(center.x() + cross_size),
            int(center.y()),
        )
        painter.drawLine(
            int(center.x()),
            int(center.y() - cross_size),
            int(center.x()),
            int(center.y() + cross_size),
        )
        painter.restore()

        outer_polygon = getattr(self.bubble_data, "outer_mask_polygon", None)
        if outer_polygon and len(outer_polygon) >= 3:
            painter.save()
            outer_pen = QPen(QColor("#55FF88"), 2 if self.isSelected() else 1)
            outer_pen.setCosmetic(True)
            painter.setPen(outer_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolygon(QPolygonF([QPointF(float(px), float(py)) for px, py in outer_polygon]))
            painter.restore()

        text_safe_polygon = getattr(self.bubble_data, "text_safe_polygon", None)
        if text_safe_polygon and len(text_safe_polygon) >= 3:
            painter.save()
            safe_pen = QPen(QColor("#FF6666"), 2 if self.isSelected() else 1)
            safe_pen.setCosmetic(True)
            painter.setPen(safe_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolygon(QPolygonF([QPointF(float(px), float(py)) for px, py in text_safe_polygon]))
            painter.restore()

    def _setup_label(self):
        name = CLASS_NAMES.get(self.cls_id, str(self.cls_id))
        self.label_item = QGraphicsSimpleTextItem(f"{name} {self.bubble_data.confidence:.2f}", self)
        font = QFont("Arial", 10);
        font.setBold(True)
        self.label_item.setFont(font)
        self.label_item.setBrush(QBrush(Qt.GlobalColor.white))

        glow = QGraphicsDropShadowEffect()
        glow.setBlurRadius(6)
        glow.setColor(QColor("#00FFFF"))
        glow.setOffset(0, 0)
        # FIX: НЕ применяем эффект сразу. Qt забирает ownership при setGraphicsEffect(),
        # и вызов setGraphicsEffect(None) УДАЛЯЕТ C++ объект, делая сохранённую ссылку
        # dangling pointer. Поэтому создаём новый экземпляр эффекта на каждый hover enter.
        # Здесь только сохраняем параметры через первый объект (уже не reusable).
        del glow  # этот объект нам не нужен — параметры захардкожены в hoverEnterEvent
        self.label_item.setVisible(False)
        self.current_scale = 1.0


    def update_label_scale(self, view_scale):
        """Обновляет масштаб текста, чтобы он оставался читаемым при зуме"""
        # Инвертируем масштаб: если зум 200% (2.0), текст уменьшаем в 2 раза
        # Но ставим минимальный порог, чтобы не исчезал совсем
        if view_scale <= 0: return
        
        # Базовый размер шрифта был 10.
        # Мы хотим, чтобы визуально размер был примерно константным на экране.
        # Поэтому мы скейлим сам item.
        
        new_scale = 1.0 / view_scale
        
        # Ограничим, чтобы не становился микроскопическим или гигантским при экстремальном зуме
        # Например, от 0.1 до 5.0
        new_scale = max(0.05, min(new_scale, 10.0))
        
        self.current_scale = new_scale
        self.label_item.setScale(new_scale)
        self.update_label_pos()

    def set_class(self, cls_id):
        self.cls_id = cls_id
        
        # Update underlying data model immediately
        if self.bubble_data:
            self.bubble_data.class_id = cls_id
            self.bubble_data.class_name = CLASS_NAMES.get(cls_id, str(cls_id))

        color = CLASS_COLORS.get(cls_id, QColor("#FFFFFF"))
        pen = QPen(color)
        pen.setWidth(1)
        pen.setCosmetic(True)
        self.setPen(pen)
        self.setBrush(QColor(0, 0, 0, 0))

        name = CLASS_NAMES.get(cls_id, str(cls_id))
        self.label_item.setText(f"{name} {self.bubble_data.confidence:.2f}")
        self.update_label_pos()

    def create_visual_handles(self):
        corners = {
            'tl': Qt.CursorShape.SizeFDiagCursor, 'tr': Qt.CursorShape.SizeBDiagCursor,
            'bl': Qt.CursorShape.SizeBDiagCursor, 'br': Qt.CursorShape.SizeFDiagCursor
        }
        for pos, cursor in corners.items():
            h = QGraphicsRectItem(-HANDLE_SIZE / 2, -HANDLE_SIZE / 2, HANDLE_SIZE, HANDLE_SIZE, self)
            h.setBrush(QBrush(Qt.GlobalColor.white))
            h.setPen(QPen(Qt.GlobalColor.black))
            h.setZValue(3)
            h.setVisible(False)
            h.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            h.setData(0, pos)
            self.handles[pos] = h
        self.update_visual_handles_pos()

    def update_visual_handles_pos(self):
        r = self.rect()
        if 'tl' in self.handles: self.handles['tl'].setPos(r.left(), r.top())
        if 'tr' in self.handles: self.handles['tr'].setPos(r.right(), r.top())
        if 'bl' in self.handles: self.handles['bl'].setPos(r.left(), r.bottom())
        if 'br' in self.handles: self.handles['br'].setPos(r.right(), r.bottom())

    def update_label_pos(self):
        # Учитываем масштаб текста, чтобы он не улетал далеко от бабла
        # Высота текста примерно 20px * scale
        offset = 20 * getattr(self, 'current_scale', 1.0)
        self.label_item.setPos(self.rect().left(), self.rect().top() - offset)

    def set_editing(self, editing):
        for h in self.handles.values(): h.setVisible(editing)
        if editing:
            self.label_item.setVisible(False)
            self.setCursor(Qt.CursorShape.SizeAllCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def set_interactive(self, enable):
        self.setAcceptHoverEvents(enable)
        if enable:
            self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton | Qt.MouseButton.RightButton)
        else:
            self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)

    def update_visuals(self):
        self.update_visual_handles_pos()
        self.update_label_pos()
        self.view.refresh_dimmer_state()

    def get_handle_at(self, scene_pos):
        transform = self.view.transform();
        scale = transform.m11()
        scene_margin = SCREEN_HIT_MARGIN / scale
        r = self.rect();
        x, y, w, h = r.x(), r.y(), r.width(), r.height()
        px, py = scene_pos.x(), scene_pos.y()

        corner_dist = scene_margin * 1.5
        if abs(px - x) < corner_dist and abs(py - y) < corner_dist: return 'tl', Qt.CursorShape.SizeFDiagCursor
        if abs(px - (x + w)) < corner_dist and abs(py - y) < corner_dist: return 'tr', Qt.CursorShape.SizeBDiagCursor
        if abs(px - x) < corner_dist and abs(py - (y + h)) < corner_dist: return 'bl', Qt.CursorShape.SizeBDiagCursor
        if abs(px - (x + w)) < corner_dist and abs(
            py - (y + h)) < corner_dist: return 'br', Qt.CursorShape.SizeFDiagCursor

        if abs(py - y) < scene_margin and x < px < x + w: return 't', Qt.CursorShape.SizeVerCursor
        if abs(py - (y + h)) < scene_margin and x < px < x + w: return 'b', Qt.CursorShape.SizeVerCursor
        if abs(px - x) < scene_margin and y < py < y + h: return 'l', Qt.CursorShape.SizeHorCursor
        if abs(px - (x + w)) < scene_margin and y < py < y + h: return 'r', Qt.CursorShape.SizeHorCursor
        return None, None

    # --- EVENTS ---

    def contextMenuEvent(self, event):
        if self.view.current_tool != ToolMode.EDIT: return
        menu = QMenu()
        header = QAction(f"Class: {CLASS_NAMES.get(self.cls_id, '?')}", menu);
        header.setEnabled(False)
        menu.addAction(header);
        menu.addSeparator()

        class_menu = menu.addMenu("Change Class")
        for cid, cname in CLASS_NAMES.items():
            action = QAction(cname, menu)
            if cid == self.cls_id: action.setCheckable(True); action.setChecked(True)
            action.triggered.connect(lambda checked, c=cid: self.change_class_action(c))
            class_menu.addAction(action)

        menu.addSeparator()
        edit_text_action = QAction("Изменить текст / Edit text", menu)
        edit_text_action.triggered.connect(self._edit_text_action)
        menu.addAction(edit_text_action)
        ocr_action = QAction("Распознать (OCR) этот бабл", menu)
        ocr_action.triggered.connect(self._ocr_bubble_action)
        menu.addAction(ocr_action)
        menu.addSeparator()
        del_action = QAction("Delete Box", menu)
        del_action.triggered.connect(self.delete_item_action)
        menu.addAction(del_action)
        menu.exec(event.screenPos())
        event.accept()

    def _edit_text_action(self):
        if getattr(self.view, "on_bubble_edit_text_requested", None):
            self.view.on_bubble_edit_text_requested(
                self.bubble_data.id,
                (self.bubble_data.text_content or "").strip()
            )

    def _ocr_bubble_action(self):
        if getattr(self.view, "on_bubble_ocr_requested", None):
            self.view.on_bubble_ocr_requested(self.bubble_data.id)

    def change_class_action(self, new_cls_id):
        if new_cls_id != self.cls_id:
            cmd = ChangeClassCommand(self, self.cls_id, new_cls_id)
            self.view.undo_stack.push(cmd)

    def delete_item_action(self):
        self.view.delete_bubble(self)

    def hoverMoveEvent(self, event):
        if self.view.current_tool != ToolMode.EDIT and self.view.current_tool != ToolMode.VIEW: return
        
        if self.view.current_tool == ToolMode.VIEW:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            super().hoverMoveEvent(event)
            return

        if self.view.selected_bubble == self:
            handle_code, cursor = self.get_handle_at(event.scenePos())
            if handle_code:
                self.setCursor(cursor)
            else:
                self.setCursor(Qt.CursorShape.SizeAllCursor)
        else:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        super().hoverMoveEvent(event)

    def hoverEnterEvent(self, event):
        if self.view.current_tool != ToolMode.EDIT and self.view.current_tool != ToolMode.VIEW: return
        if self.view.selected_bubble and self.view.selected_bubble != self: return
        self.view.setDragMode(self.view.DragMode.NoDrag)
        if not self.isSelected():
            # FIX: создаём НОВЫЙ экземпляр эффекта на каждый hover.
            # Qt забирает ownership при setGraphicsEffect() и удаляет объект при 
            # setGraphicsEffect(None), поэтому нельзя переиспользовать один экземпляр.
            glow = QGraphicsDropShadowEffect()
            glow.setBlurRadius(6)
            glow.setColor(QColor("#00FFFF"))
            glow.setOffset(0, 0)
            self.label_item.setGraphicsEffect(glow)
            self.label_item.setVisible(True)
            if self.view.dimmer_item is not None:  # FIX: guard against None (0xC0000005)
                self.view.dimmer_item.setBrush(QBrush(QColor(0, 0, 0, 200)))
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event):
        if self.view.current_tool != ToolMode.EDIT and self.view.current_tool != ToolMode.VIEW: return
        if self.view.selected_bubble and self.view.selected_bubble != self: return
        self.view.setDragMode(self.view.DragMode.ScrollHandDrag)
        if not self.isSelected():
            self.label_item.setVisible(False)
            # FIX: снимаем эффект при скрытии label, чтобы Qt сразу освободил
            # GPU-буфер блюра и не держал его для 178 невидимых элементов.
            self.label_item.setGraphicsEffect(None)
            if self.view.dimmer_item is not None:  # FIX: guard against None (0xC0000005)
                self.view.dimmer_item.setBrush(QBrush(QColor(0, 0, 0, 150)))
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event):
        # Allow selection in VIEW mode too
        if self.view.current_tool != ToolMode.EDIT and self.view.current_tool != ToolMode.VIEW: return
        
        if event.button() == Qt.MouseButton.LeftButton:
            if self.view.selected_bubble and self.view.selected_bubble != self: return
            
            # В режиме VIEW только выделение, без изменения размеров
            if self.view.current_tool == ToolMode.EDIT:
                self.start_rect = self.rect()
                self.start_mouse_pos = event.scenePos()
                handle_code, _ = self.get_handle_at(event.scenePos())
                if handle_code:
                    self.resize_handle = handle_code
                    self.is_resizing = True
                elif self.view.selected_bubble == self:
                    self.resize_handle = 'move'
                    self.is_resizing = True
            
            self.view.on_item_clicked(self)
            event.accept()
        elif event.button() == Qt.MouseButton.RightButton and self.view.current_tool == ToolMode.EDIT:
            self.view.on_item_clicked(self)
            event.accept()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.is_resizing:
            curr = event.scenePos();
            diff = curr - self.start_mouse_pos;
            r = self.start_rect
            x, y, w, h = r.x(), r.y(), r.width(), r.height();
            dx, dy = diff.x(), diff.y()
            rh = self.resize_handle

            if rh == 'move':
                x += dx; y += dy
            elif rh == 'br':
                w += dx; h += dy
            elif rh == 'tl':
                x += dx; y += dy; w -= dx; h -= dy
            elif rh == 'tr':
                y += dy; w += dx; h -= dy
            elif rh == 'bl':
                x += dx; w -= dx; h += dy
            elif rh == 't':
                y += dy; h -= dy
            elif rh == 'b':
                h += dy
            elif rh == 'l':
                x += dx; w -= dx
            elif rh == 'r':
                w += dx

            if w < 10: w = 10;
            if h < 10: h = 10
            self.setRect(x, y, w, h)
            self.update_visuals()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.is_resizing:
            self.is_resizing = False
            if self.rect() != self.start_rect:
                # Обновляем Undo-стек
                cmd = TransformCommand(self, self.start_rect, self.rect())
                self.view.undo_stack.push(cmd)

                # СИНХРОНИЗАЦИЯ КООРДИНАТ С BubbleData
                # Важно для экспорта: используем финальные координаты из Canvas,
                # а не исходные координаты детекции.
                r = self.rect()
                self.bubble_data.x = int(r.x())
                self.bubble_data.y = int(r.y())
                self.bubble_data.w = int(r.width())
                self.bubble_data.h = int(r.height())
        super().mouseReleaseEvent(event)
