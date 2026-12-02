from PyQt6.QtGui import QUndoCommand
from .consts import CLASS_NAMES


# Мы не импортируем BubbleItem и EditorCanvas здесь глобально,
# чтобы избежать Circular Dependency.

class TransformCommand(QUndoCommand):
    def __init__(self, item, old_rect, new_rect):
        super().__init__()
        self.item = item
        self.old_rect = old_rect
        self.new_rect = new_rect
        self.setText("Transform Box")

    def undo(self):
        self.item.setRect(self.old_rect)
        self.item.update_visuals()

    def redo(self):
        self.item.setRect(self.new_rect)
        self.item.update_visuals()


class ChangeClassCommand(QUndoCommand):
    def __init__(self, item, old_cls, new_cls):
        super().__init__()
        self.item = item
        self.old_cls = old_cls
        self.new_cls = new_cls
        self.setText("Change Class")

    def undo(self):
        self.item.set_class(self.old_cls)

    def redo(self):
        self.item.set_class(self.new_cls)


class DeleteBubbleCommand(QUndoCommand):
    def __init__(self, view, item):
        super().__init__()
        self.view = view
        self.item = item
        self.setText("Delete Box")

    def redo(self):
        # 1. Удаляем из списка управления
        if self.item in self.view.current_bubbles:
            self.view.current_bubbles.remove(self.item)

        if hasattr(self.item, 'bubble_data') and hasattr(self.view, "_mark_bubble_deleted"):
            self.view._mark_bubble_deleted(self.item.bubble_data.id)

        # 2. Безопасно удаляем со сцены
        # Проверяем, что элемент вообще привязан к этой сцене; инвалидируем область до удаления
        if self.item.scene() is not None:
            try:
                if hasattr(self.view, "invalidate_item_region"):
                    self.view.invalidate_item_region(self.item, force_repaint=True)
                else:
                    r = self.item.mapRectToScene(self.item.boundingRect())
                    self.view.scene.invalidate(r)
            except Exception:
                pass
            # Сбрасываем hover/label/effect после первой инвалидации: эффект мог выступать за rect.
            if hasattr(self.view, "prepare_item_for_removal"):
                self.view.prepare_item_for_removal(self.item)
            else:
                self.item.set_editing(False)
                self.item.setSelected(False)
            self.view.scene.removeItem(self.item)
            try:
                if hasattr(self.view, "invalidate_item_region"):
                    self.view.invalidate_item_region(self.item, force_repaint=True)
            except Exception:
                pass
            # FIX: scene.update() без аргументов принудительно перерисовывает весь viewport
            # (аналог FullViewportUpdate для одного кадра). Нужно при SmartViewportUpdate
            # чтобы Qt восстановил фон на месте удалённого элемента — иначе остаётся призрак.
            self.view.scene.update()


        # 3. Обработка выделения
        if self.view.selected_bubble == self.item:
            self.view.selected_bubble = None
            self.view.reset_interactive_mode()

        # 4. Синхронизация с repository и внутренним маппингом (Fix 0xC0000005)
        if hasattr(self.item, 'bubble_data'):
            bid = self.item.bubble_data.id
            if bid in self.view._bubble_items:
                del self.view._bubble_items[bid]
            
            if hasattr(self.view, 'on_bubble_deleted_callback') and self.view.on_bubble_deleted_callback:
                self.view.on_bubble_deleted_callback(bid)

        # Обновляем диммер немедленно (immediate=True) чтобы не было ghost artifacts
        self.view.refresh_dimmer_state(immediate=True)
        self.view.viewport().update()

    def undo(self):
        # Проверяем, не добавлен ли уже (на всякий случай)
        if self.item.scene() != self.view.scene:
            self.view.scene.addItem(self.item)

        self.item.setVisible(True)

        if self.item not in self.view.current_bubbles:
            self.view.current_bubbles.append(self.item)
            
        if hasattr(self.item, 'bubble_data'):
            if hasattr(self.view, "_unmark_bubble_deleted"):
                self.view._unmark_bubble_deleted(self.item.bubble_data.id)
            self.view._bubble_items[self.item.bubble_data.id] = self.item
            if hasattr(self.view, 'on_bubble_created_callback') and self.view.on_bubble_created_callback:
                try:
                    self.view.on_bubble_created_callback(self.item.bubble_data)
                except Exception as e:
                    print(f"[DeleteBubbleCommand] WARNING: restore callback failed: {e}")

        self.item.set_editing(False)
        self.item.setSelected(False)

        if self.view.selected_bubble:
            self.item.setOpacity(0.3)
            self.item.set_interactive(False)
        else:
            self.item.setOpacity(1.0)
            self.item.set_interactive(True)

        self.item.update_visuals()
        self.view.refresh_dimmer_state(immediate=True)
        
        # При undo нужно добавить обратно в repository (если есть callback)
        # Но это сложнее, т.к. нужно восстановить BubbleData из item
        # Пока оставляем без синхронизации при undo - это редко используется


class CreateBubbleCommand(QUndoCommand):
    def __init__(self, view, rect, cls_id):
        super().__init__()
        self.view = view
        self.rect = rect
        self.cls_id = cls_id
        self.item = None

    def redo(self):
        # Импорт здесь, чтобы разорвать круг зависимостей
        from utils.types_struct import BubbleData
        from .items import BubbleItem
        try:
            from utils.debug_log import debug_log
        except Exception:
            debug_log = None

        existing_ids = [
            item.bubble_data.id
            for item in self.view.current_bubbles
            if hasattr(item, 'bubble_data') and item.bubble_data is not None
        ]
        new_id = (max(existing_ids) + 1) if existing_ids else 1
        # Создаем структуру данных
        b_data = BubbleData(new_id, self.cls_id, CLASS_NAMES[self.cls_id],
                            int(self.rect.x()), int(self.rect.y()),
                            int(self.rect.width()), int(self.rect.height()), 1.0)

        self.item = BubbleItem(b_data, self.view)
        self.item.setZValue(10)
        self.view.scene.addItem(self.item)
        self.view.current_bubbles.append(self.item)
        if hasattr(self.view, "_unmark_bubble_deleted"):
            self.view._unmark_bubble_deleted(new_id)
        self.view._bubble_items[new_id] = self.item

        if debug_log is not None:
            try:
                debug_log(
                    "CreateBubbleCommand",
                    f"redo new_id={new_id} class_id={self.cls_id} rect=({int(self.rect.x())},"
                    f"{int(self.rect.y())},{int(self.rect.width())},{int(self.rect.height())}) "
                    f"total_after={len(self.view.current_bubbles)}"
                )
            except Exception:
                pass

        # Синхронизация с repository (Create tool)
        if hasattr(self.view, 'on_bubble_created_callback') and self.view.on_bubble_created_callback and b_data:
            try:
                self.view.on_bubble_created_callback(b_data)
            except Exception as e:
                print(f"[CreateBubbleCommand] WARNING: on_bubble_created_callback failed: {e}")
                import traceback; traceback.print_exc()

        # Сразу выделяем
        self.view.on_item_clicked(self.item)
        self.view.refresh_dimmer_state()

    def undo(self):
        # Используем метод view для удаления (но без добавления в стек, т.к. это undo)
        self.view.delete_bubble(self.item, add_to_stack=False)
