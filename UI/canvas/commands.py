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

        # 2. Безопасно удаляем со сцены
        # Сбрасываем визуальные состояния перед удалением
        self.item.set_editing(False)
        self.item.setSelected(False)

        # Проверяем, что элемент вообще привязан к этой сцене; инвалидируем область до удаления
        if self.item.scene() is not None:
            try:
                r = self.item.mapRectToScene(self.item.rect())
                self.view.scene.invalidate(r)
            except Exception:
                pass
            self.view.scene.removeItem(self.item)

        # 3. Обработка выделения
        if self.view.selected_bubble == self.item:
            self.view.selected_bubble = None
            self.view.reset_interactive_mode()

        # 4. Синхронизация с repository (для зарефакторенной версии)
        if hasattr(self.item, 'bubble_data') and hasattr(self.view, 'on_bubble_deleted_callback'):
            bubble_id = self.item.bubble_data.id if hasattr(self.item, 'bubble_data') else None
            if bubble_id is not None and self.view.on_bubble_deleted_callback:
                self.view.on_bubble_deleted_callback(bubble_id)

        # Обновляем диммер (если это не вызывает краш)
        self.view.refresh_dimmer_state()
        self.view.viewport().update()

    def undo(self):
        # Проверяем, не добавлен ли уже (на всякий случай)
        if self.item.scene() != self.view.scene:
            self.view.scene.addItem(self.item)

        if self.item not in self.view.current_bubbles:
            self.view.current_bubbles.append(self.item)

        self.item.set_editing(False)
        self.item.setSelected(False)

        if self.view.selected_bubble:
            self.item.setOpacity(0.3)
            self.item.set_interactive(False)
        else:
            self.item.setOpacity(1.0)
            self.item.set_interactive(True)

        self.item.update_visuals()
        self.view.refresh_dimmer_state()
        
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

        new_id = len(self.view.current_bubbles) + 100
        # Создаем структуру данных
        b_data = BubbleData(new_id, self.cls_id, CLASS_NAMES[self.cls_id],
                            int(self.rect.x()), int(self.rect.y()),
                            int(self.rect.width()), int(self.rect.height()), 1.0)

        self.item = BubbleItem(b_data, self.view)
        self.item.setZValue(10)
        self.view.scene.addItem(self.item)
        self.view.current_bubbles.append(self.item)

        # Синхронизация с repository (Create tool)
        if self.view.on_bubble_created_callback and b_data:
            try:
                self.view.on_bubble_created_callback(b_data)
            except Exception:
                pass

        # Сразу выделяем
        self.view.on_item_clicked(self.item)
        self.view.refresh_dimmer_state()

    def undo(self):
        # Используем метод view для удаления (но без добавления в стек, т.к. это undo)
        self.view.delete_bubble(self.item, add_to_stack=False)
