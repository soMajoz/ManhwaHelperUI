# -*- coding: utf-8 -*-
"""
Main ViewModel (MVVM Pattern)
Управляет состоянием и бизнес-логикой UI, отделяя от View
Принцип: Separation of Concerns - разделение UI и логики
"""

import os
from typing import List, Optional, Callable
from PyQt6.QtCore import QObject, pyqtSignal, QSettings

from utils.types_struct import BubbleData
from application.services import DetectionService, OCRService, ExportService
from core.repositories import InMemoryBubbleRepository
from utils.redakt_manager import RedaktManager

# Workers для фоновых операций
from UI.workers import (
    DetectionWorker,
    ScanWorker,
    OCRWorker,
    ExportWorker,
    RedaktLoadWorker,
    RedaktMatchWorker,
    RedaktMatchWorkerVector,
    LanguageChangeWorker
)


class MainViewModel(QObject):
    """
    ViewModel для главного окна приложения.
    Управляет состоянием и координирует сервисы.
    """
    
    # === SIGNALS (Observable State Changes) ===
    bubbles_changed = pyqtSignal(list)  # Изменение списка bubbles
    loading_changed = pyqtSignal(bool)  # Изменение статуса загрузки
    page_changed = pyqtSignal(int)  # Изменение текущей страницы
    status_message = pyqtSignal(str)  # Сообщение для статус бара
    error_occurred = pyqtSignal(str)  # Ошибка
    
    # Scan-specific signals
    scan_started = pyqtSignal()  # Начало сканирования
    scan_finished = pyqtSignal(list)  # Завершение сканирования (список bubbles)
    scan_error = pyqtSignal(str)  # Ошибка сканирования
    
    # Redakt signals
    redakt_loaded = pyqtSignal(bool, str, int)  # success, message, count
    redakt_match_done = pyqtSignal()  # завершение Paste Redakt (AI) — успех или ошибка
    redakt_lines_changed = pyqtSignal()  # список строк редакта изменён (добавление/редактирование/удаление)
    
    # Export
    export_finished = pyqtSignal(int)  # count — завершение экспорта в PS
    
    # Language change signal
    language_changed = pyqtSignal(str)  # language_code
    
    def __init__(
        self,
        detection_service: DetectionService,
        ocr_service: OCRService,
        export_service: ExportService,
        repository: InMemoryBubbleRepository,
        settings: QSettings
    ):
        """
        Args:
            detection_service: Сервис детекции
            ocr_service: Сервис OCR
            export_service: Сервис экспорта
            repository: Репозиторий для прямого доступа
            settings: QSettings для сохранения состояния
        """
        super().__init__()
        
        # Services (через DI)
        self._detection_service = detection_service
        self._ocr_service = ocr_service
        self._export_service = export_service
        self._repository = repository
        self._settings = settings
        
        # Redakt Manager (legacy utility)
        self._redakt_manager = RedaktManager()
        
        # Observable State
        self._current_page = 1
        self._is_loading = False
        self._current_image_path: Optional[str] = None
        self._clean_bugs_executed = False
        self._style_detection_executed = False
        
        # Background Workers (флаги безопасности)
        self._active_workers = {
            'detection': None,
            'ocr': None,
            'export': None,
            'redakt_load': None,
            'redakt_match': None,
            'language_change': None
        }
        
        # Restore saved state
        self._restore_state()
    
    # === STATE PROPERTIES ===
    
    @property
    def current_page(self) -> int:
        """Текущая страница Photoshop"""
        return self._current_page
    
    @current_page.setter
    def current_page(self, value: int):
        if self._current_page != value:
            self._current_page = value
            self.page_changed.emit(value)
            self._save_state()
    
    @property
    def is_loading(self) -> bool:
        """Флаг загрузки"""
        return self._is_loading
    
    @is_loading.setter
    def is_loading(self, value: bool):
        if self._is_loading != value:
            self._is_loading = value
            self.loading_changed.emit(value)
    
    @property
    def bubbles(self) -> List[BubbleData]:
        """Текущие bubbles"""
        return self._repository.get_all()
    
    @property
    def bubble_count(self) -> int:
        """Количество bubbles"""
        return self._repository.count()
    
    # === COMMANDS (Actions) ===
    
    def start_scan(self) -> None:
        """
        Начать сканирование: скриншот Photoshop и детекция выполняются в фоне (без фриза UI).
        """
        import os

        if self._any_worker_active():
            self.error_occurred.emit("Another operation is in progress. Please wait.")
            return

        try:
            self.scan_started.emit()
            self.is_loading = True
            temp_path = os.path.join(os.getcwd(), "temp_scan.png")
            ps_bridge = self._export_service._ps_bridge

            worker = ScanWorker(ps_bridge, self._detection_service, temp_path)
            self._active_workers['detection'] = worker

            worker.progress.connect(self.status_message.emit)
            worker.finished.connect(self._on_detection_finished)
            worker.error.connect(self._on_detection_error)
            worker.finished.connect(lambda: self._cleanup_worker('detection'))
            worker.error.connect(lambda: self._cleanup_worker('detection'))

            worker.start()
        except Exception as e:
            self.scan_error.emit(str(e))
            self.is_loading = False
    
    def _run_detection_async(self, image_path: str) -> None:
        """
        Запустить детекцию в отдельном потоке (чтобы не блокировать UI)
        """
        # Создать worker
        worker = DetectionWorker(self._detection_service, image_path)
        
        # Сохранить ссылку на worker
        self._active_workers['detection'] = worker
        
        # Подключить сигналы
        worker.finished.connect(self._on_detection_finished)
        worker.error.connect(self._on_detection_error)
        worker.progress.connect(lambda msg: self.status_message.emit(msg))
        
        # Очистка после завершения
        worker.finished.connect(lambda: self._cleanup_worker('detection'))
        worker.error.connect(lambda: self._cleanup_worker('detection'))
        
        # Запустить
        worker.start()
    
    def _on_detection_finished(self, image_path: str, bubbles: list) -> None:
        """Обработка завершения детекции"""
        self._current_image_path = image_path
        
        # Emit результаты детекции сразу
        self.bubbles_changed.emit(bubbles)
        self.scan_finished.emit(bubbles)
        
        # Run OCR on detected bubbles (в фоне)
        if bubbles:
            self.status_message.emit(f"Running OCR on {len(bubbles)} bubbles...")
            self._run_ocr_async(bubbles, image_path)
        else:
            self.status_message.emit(f"Scan complete: 0 bubbles found")
            self.is_loading = False
    
    def _run_ocr_async(self, bubbles: list, image_path: str) -> None:
        """
        Запустить OCR на всех bubbles в фоновом потоке
        
        Args:
            bubbles: Список BubbleData
            image_path: Путь к изображению
        """
        # Показать сообщение о первой инициализации OCR
        self.status_message.emit("Starting OCR (initializing models on first use)...")
        
        # Создать worker
        worker = OCRWorker(
            self._ocr_service,
            bubbles,
            image_path,
            self._repository
        )
        
        # Сохранить ссылку
        self._active_workers['ocr'] = worker
        
        # Подключить сигналы
        worker.finished.connect(self._on_ocr_finished)
        worker.error.connect(self._on_ocr_error)
        worker.progress.connect(self._on_ocr_progress)
        worker.bubble_ocr_done.connect(self._on_bubble_ocr_done)
        
        # Очистка после завершения
        worker.finished.connect(lambda: self._cleanup_worker('ocr'))
        worker.error.connect(lambda: self._cleanup_worker('ocr'))
        
        # Запустить
        worker.start()
    
    def _on_ocr_finished(self):
        """OCR завершён"""
        self.status_message.emit("OCR complete!")
        self.bubbles_changed.emit(self._repository.get_all())
        self.is_loading = False
    
    def _on_ocr_error(self, error_msg: str):
        """Ошибка OCR"""
        self.error_occurred.emit(f"OCR failed: {error_msg}")
        self.is_loading = False
    
    def _on_ocr_progress(self, current: int, total: int, bubble_id: str):
        """Прогресс OCR"""
        self.status_message.emit(f"OCR: {current}/{total} bubbles...")
    
    def _on_bubble_ocr_done(self, bubble, text: str):
        """OCR одного bubble завершён"""
        # Можно обновить UI для конкретного bubble
        pass
    
    def _on_detection_error(self, error_msg: str) -> None:
        """Обработка ошибки детекции"""
        self.scan_error.emit(error_msg)
        self.error_occurred.emit(f"Detection failed: {error_msg}")
        self.is_loading = False
    
    def scan_photoshop(self, image_path: str) -> None:
        """
        Сканировать Photoshop и обнаружить bubbles
        
        Args:
            image_path: Путь к сохраненному скриншоту
        """
        try:
            self.scan_started.emit()
            self.is_loading = True
            self.status_message.emit("Scanning Photoshop...")
            
            # Детекция через сервис
            bubbles = self._detection_service.detect_and_store(image_path)
            
            self._current_image_path = image_path
            self.bubbles_changed.emit(bubbles)
            self.scan_finished.emit(bubbles)
            self.status_message.emit(f"Found {len(bubbles)} bubbles")
            
        except Exception as e:
            self.scan_error.emit(str(e))
            self.error_occurred.emit(f"Scan failed: {e}")
        finally:
            self.is_loading = False
    
    def run_ocr_on_bubble(self, bubble: BubbleData, image_crop) -> str:
        """
        Распознать текст на bubble
        
        Args:
            bubble: Данные bubble
            image_crop: Вырезанное изображение bubble
            
        Returns:
            Распознанный текст
        """
        try:
            result = self._ocr_service.recognize(image_crop)
            if result.is_valid():
                bubble.text_content = result.text
                self._repository.update(bubble)
                return result.text
            return ""
        except Exception as e:
            print(f"[ViewModel] OCR failed for bubble {bubble.id}: {e}")
            return ""
    
    def start_export(self) -> None:
        """
        Начать экспорт в Photoshop (wrapper для совместимости с MainWindow)
        """
        self.export_to_photoshop()
    
    def export_to_photoshop(self) -> int:
        """
        Экспортировать все bubbles в Photoshop.
        ВАЖНО: Выполняется в главном потоке, т.к. Photoshop COM (win32com) требует STA
        и вызов DoJavaScript из worker-потока приводит к крашу 0xC0000409.
        """
        if self._any_worker_active():
            self.error_occurred.emit("Another operation is in progress. Please wait.")
            return 0
        
        try:
            self.is_loading = True
            preset_name = self._settings.value("preset_style", "")
            if preset_name:
                print(f"[ViewModel] Using preset for export: {preset_name}")
                self.status_message.emit(f"Exporting to Photoshop ({preset_name})...")
            else:
                print("[ViewModel] No preset selected, using default")
                self.status_message.emit("Exporting to Photoshop...")
            
            # Отложить на следующую итерацию event loop — выполняем в главном потоке
            from PyQt6.QtCore import QTimer
            QTimer.singleShot(0, lambda: self._run_export_on_main_thread(preset_name or None))
            return 0
        except Exception as e:
            self.error_occurred.emit(f"Export failed: {e}")
            self.is_loading = False
            return 0
    
    def _run_export_on_main_thread(self, preset_name: Optional[str]) -> None:
        """
        Запустить экспорт через subprocess в worker.
        Photoshop COM может крашить процесс (0xC0000409) — subprocess изолирует краш.
        """
        try:
            bubbles = self._repository.get_all()
            if not bubbles:
                self._on_export_finished(0)
                return
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            worker = ExportWorker(bubbles, preset_name=preset_name, project_root=project_root)
            self._active_workers["export"] = worker
            worker.finished.connect(self._on_export_finished)
            worker.error.connect(self._on_export_error)
            worker.finished.connect(lambda: self._cleanup_worker("export"))
            worker.error.connect(lambda: self._cleanup_worker("export"))
            worker.start()
        except Exception as e:
            self._on_export_error(str(e))
    
    def _on_export_finished(self, count: int):
        """Экспорт завершён"""
        self.status_message.emit(f"Export complete: {count} layers")
        self.export_finished.emit(count)
        self.is_loading = False
    
    def _on_export_error(self, error_msg: str):
        """Ошибка экспорта"""
        self.error_occurred.emit(f"Export failed: {error_msg}")
        self.is_loading = False
    
    def _on_export_progress(self, current: int, total: int):
        """Прогресс экспорта"""
        self.status_message.emit(f"Exporting: {current}/{total}...")
    
    def add_bubble(self, bubble: BubbleData) -> None:
        """Добавить новый bubble (вызывается из canvas при создании)."""
        self._repository.add(bubble)
        # НЕ эмитим bubbles_changed — canvas уже добавил элемент (иначе set_bubbles перезапишет canvas)
    
    def update_bubble(self, bubble: BubbleData) -> None:
        """Обновить существующий bubble"""
        self._repository.update(bubble)
        self.bubbles_changed.emit(self.bubbles)
    
    def sync_bubbles_from_canvas(self, canvas_bubbles: list) -> None:
        """
        Синхронизировать координаты из Canvas в репозиторий.
        КРИТИЧНО для экспорта: Canvas имеет актуальные координаты после перемещения/ресайза.
        """
        for item in canvas_bubbles:
            if hasattr(item, 'bubble_data'):
                bubble = item.bubble_data
                try:
                    scene_rect = item.sceneBoundingRect()
                    bubble.x = int(scene_rect.x())
                    bubble.y = int(scene_rect.y())
                    bubble.w = int(scene_rect.width())
                    bubble.h = int(scene_rect.height())
                    self._repository.update(bubble)
                except Exception as e:
                    print(f"[Sync] Bubble {bubble.id} skip: {e}")
        print(f"[MainViewModel] Synced {len(canvas_bubbles)} bubbles from Canvas to repository")
    
    def sync_from_collected_data(self, updates: list) -> None:
        """
        Синхронизировать репозиторий из предсобранных данных (без передачи Qt-объектов).
        updates: list of full bubble dicts (to_dict + coords). Добавляет новые, обновляет существующие.
        """
        added = 0
        updated = 0
        for u in updates:
            if not isinstance(u, dict) or u.get('id') is None:
                continue
            bid = u['id']
            bubble = self._repository.get_by_id(bid)
            if bubble:
                for k, v in u.items():
                    if k == 'id' or not hasattr(bubble, k):
                        continue
                    if v is None:
                        continue
                    try:
                        if k in ('x', 'y', 'w', 'h', 'class_id'):
                            setattr(bubble, k, int(v))
                        elif k in ('stroke_width', 'stroke_opacity', 'glow_size', 'glow_spread', 'glow_opacity',
                                   'gradient_angle', 'gradient_opacity', 'gradient_scale', 'confidence'):
                            setattr(bubble, k, float(v))
                        elif k in ('stroke_enabled', 'glow_enabled', 'gradient_enabled', 'gradient_reverse',
                                   'gradient_align', 'text_validated', 'processed'):
                            setattr(bubble, k, bool(v))
                        else:
                            setattr(bubble, k, v)
                    except (TypeError, ValueError):
                        pass
                self._repository.update(bubble)
                updated += 1
            else:
                try:
                    new_b = BubbleData.from_dict(u)
                    self._repository.add(new_b)
                    added += 1
                except Exception as e:
                    print(f"[Sync] Skip add bubble {bid}: {e}")
        print(f"[MainViewModel] Synced {len(updates)} bubbles (added={added}, updated={updated})")
    
    def set_bubble_text(self, bubble_id: int, text: str) -> None:
        """Задать текст бабла (ручная правка / ввод с ПКМ)."""
        bubble = self._repository.get_by_id(bubble_id)
        if bubble is None:
            return
        bubble.text_content = str(text or "").strip()
        self._repository.update(bubble)
        # Не эмитим bubbles_changed — данные те же объекты, что и на канвасе; панель редакта обновит главное окно при необходимости

    def remove_bubble(self, bubble_id: int) -> None:
        """Удалить bubble (вызывается из canvas при удалении). Снять связь с редакт-строками."""
        self._repository.remove(bubble_id)
        # Снять подсветку «соотнесённая» у строк редакта, привязанных к этому баблу
        if self._redakt_manager and self._redakt_manager.lines:
            for line in self._redakt_manager.lines:
                if line.get("matched_bubble_id") == bubble_id:
                    line["used"] = False
                    line["matched_bubble_id"] = None
        # НЕ эмитим bubbles_changed — canvas уже удалил элемент. Иначе set_bubbles перезапишет
        # canvas списком из repo и удалит пользовательские пузыри (которые только на canvas).
    
    def clean_empty_bubbles(self) -> dict:
        """
        Очистить пустые bubbles (Clean Bugs functionality).
        
        Returns:
            dict с результатами: {'removed': int, 'kept': int}
        """
        try:
            self.is_loading = True
            self.status_message.emit("Cleaning empty bubbles...")
            
            all_bubbles = self._repository.get_all()
            removed_count = 0
            kept_count = 0
            
            for bubble in all_bubbles[:]:  # Iterate over copy
                if not bubble.text_content or len(str(bubble.text_content).strip()) == 0:
                    # Remove empty bubble
                    self._repository.remove(bubble.id)
                    removed_count += 1
                else:
                    kept_count += 1
            
            # Emit updated bubbles
            self.bubbles_changed.emit(self._repository.get_all())
            self._clean_bugs_executed = True
            
            result = {'removed': removed_count, 'kept': kept_count}
            self.status_message.emit(f"Clean complete: Removed {removed_count}, Kept {kept_count}")
            
            return result
            
        except Exception as e:
            self.error_occurred.emit(f"Clean bugs failed: {e}")
            return {'removed': 0, 'kept': 0}
        finally:
            self.is_loading = False
    
    def clear_bubbles(self) -> None:
        """Очистить все bubbles"""
        self._repository.clear()
        self.bubbles_changed.emit([])
        self._clean_bugs_executed = False
        self._style_detection_executed = False
    
    def navigate_to_page(self, page: int) -> None:
        """
        Переключиться на страницу Photoshop документа
        
        Args:
            page: Номер страницы (1-based index)
        """
        try:
            ps_bridge = self._export_service._ps_bridge
            
            # Get document count
            doc_count = ps_bridge.get_document_count()
            
            if page < 1 or page > doc_count:
                self.error_occurred.emit(f"Invalid page number: {page} (available: 1-{doc_count})")
                return
            
            # Activate document
            if ps_bridge.activate_document_by_index(page):
                self.current_page = page
                self.status_message.emit(f"Switched to page {page}")
                
                # Clear current bubbles when switching pages
                self._repository.clear()
                self.bubbles_changed.emit([])
            else:
                self.error_occurred.emit(f"Failed to activate page {page}")
                
        except Exception as e:
            self.error_occurred.emit(f"Page navigation failed: {e}")
    
    def navigate_prev_page(self) -> None:
        """Переключиться на предыдущую страницу. Если уже на первой — не делать."""
        if self.current_page <= 1:
            return
        self.navigate_to_page(self.current_page - 1)
    
    def navigate_next_page(self) -> None:
        """Переключиться на следующую страницу. Если дальше листать некуда (одна страница или уже на последней) — не делать."""
        try:
            ps_bridge = self._export_service._ps_bridge
            if not ps_bridge.is_connected() and not ps_bridge.connect():
                self.error_occurred.emit("Not connected to Photoshop")
                return
            doc_count = ps_bridge.get_document_count()
            if doc_count <= 0:
                return  # Нет документов — не листаем, не показываем «неподключен»
            if self.current_page >= doc_count:
                return  # Уже на последней странице или одна страница — не листаем
            self.navigate_to_page(self.current_page + 1)
        except Exception as e:
            self.error_occurred.emit(f"Page navigation: {e}")
    
    def set_ocr_language(self, lang: str) -> None:
        """Установить язык OCR (wrapper для совместимости с MainWindow)"""
        self.change_ocr_language(lang)
    
    def change_ocr_language(self, lang: str) -> None:
        """
        Изменить язык OCR (асинхронно, т.к. реинициализация модели долгая)
        """
        from PyQt6.QtCore import QTimer, QCoreApplication
        
        # Проверка на конкурентные операции
        if self._any_worker_active():
            self.error_occurred.emit("Cannot change language while another operation is in progress. Please wait.")
            return
        
        try:
            self.is_loading = True
            self.status_message.emit(f"Changing OCR language to {lang}...")
            
            # Создать worker
            worker = LanguageChangeWorker(self._ocr_service, lang)
            
            # Сохранить ссылку
            self._active_workers['language_change'] = worker
            
            # Создать таймер для обработки событий UI во время работы worker
            ui_refresh_timer = QTimer()
            ui_refresh_timer.setInterval(50)  # Обновлять каждые 50ms
            ui_refresh_timer.timeout.connect(lambda: QCoreApplication.processEvents())
            
            # Остановить таймер при завершении
            def cleanup_with_timer():
                ui_refresh_timer.stop()
                self._cleanup_worker('language_change')
            
            # Подключить сигналы
            worker.finished.connect(lambda lang_code: self._on_language_changed(lang_code, lang))
            worker.error.connect(self._on_language_change_error)
            worker.progress.connect(lambda msg: self.status_message.emit(msg))
            
            # Очистка после завершения (с остановкой таймера)
            worker.finished.connect(cleanup_with_timer)
            worker.error.connect(cleanup_with_timer)
            
            # Запустить таймер
            ui_refresh_timer.start()
            
            # Запустить worker
            worker.start()
            
        except Exception as e:
            self.error_occurred.emit(f"Failed to change language: {e}")
            self.is_loading = False
    
    def _on_language_changed(self, lang_code: str, original_lang: str):
        """Язык OCR изменён"""
        self.is_loading = False
        self._settings.setValue("ocr_language", original_lang)
        
        # Emit signal для UI
        self.language_changed.emit(lang_code)
        
        self.status_message.emit(f"Language changed to {lang_code}")
        print(f"[ViewModel] ✓ OCR language changed to: {lang_code}")
    
    def _on_language_change_error(self, error_msg: str):
        """Ошибка смены языка"""
        self.is_loading = False
        self.error_occurred.emit(f"Failed to change language: {error_msg}")
        print(f"[ViewModel] ✗ Language change error: {error_msg}")
    
    # === QUERIES ===
    
    def get_bubble_by_id(self, bubble_id: int) -> Optional[BubbleData]:
        """Получить bubble по ID"""
        return self._repository.get_by_id(bubble_id)
    
    def is_photoshop_available(self) -> bool:
        """Проверка доступности Photoshop"""
        return self._export_service.is_photoshop_available()
    
    # === REDAKT MANAGEMENT ===
    
    def load_redakt_file(self, file_path: str) -> dict:
        """
        Загрузить файл редакта (.txt или .docx) асинхронно
        
        Args:
            file_path: Путь к файлу
            
        Returns:
            dict с результатом: {'success': bool, 'message': str, 'count': int, 'async': bool}
        """
        # Проверка на конкурентные операции
        if self._any_worker_active():
            error_msg = "Another operation is in progress. Please wait."
            self.error_occurred.emit(error_msg)
            return {'success': False, 'message': error_msg, 'count': 0, 'async': False}
        
        try:
            print(f"[ViewModel] Loading redakt file: {file_path}")
            
            # Проверка существования файла
            import os
            if not os.path.exists(file_path):
                error_msg = f"File not found: {file_path}"
                print(f"[ViewModel] ✗ {error_msg}")
                self.error_occurred.emit(error_msg)
                return {'success': False, 'message': error_msg, 'count': 0, 'async': False}
            
            self.is_loading = True
            self.status_message.emit("Loading redakt...")
            
            # Создать worker
            worker = RedaktLoadWorker(self._redakt_manager, file_path)
            
            # Сохранить ссылку
            self._active_workers['redakt_load'] = worker
            
            # Подключить сигналы
            worker.finished.connect(self._on_redakt_load_finished)
            worker.error.connect(self._on_redakt_load_error)
            worker.progress.connect(lambda msg: self.status_message.emit(msg))
            
            # Очистка после завершения
            worker.finished.connect(lambda: self._cleanup_worker('redakt_load'))
            worker.error.connect(lambda: self._cleanup_worker('redakt_load'))
            
            # Запустить
            worker.start()
            
            # Возвращаем pending результат (реальный результат придёт через сигнал)
            return {'success': True, 'message': 'Loading...', 'count': 0, 'async': True}
            
        except Exception as e:
            error_msg = f"Failed to load redakt: {e}"
            print(f"[ViewModel] ✗ Exception: {e}")
            import traceback
            traceback.print_exc()
            self.error_occurred.emit(error_msg)
            self.is_loading = False
            return {'success': False, 'message': error_msg, 'count': 0, 'async': False}
    
    def _on_redakt_load_finished(self, success: bool, message: str, count: int):
        """Загрузка редакта завершена. Применяем пользовательские фильтры (пометка красным)."""
        try:
            self.is_loading = False
            
            print(f"[ViewModel] Redakt load finished: success={success}, count={count}")
            
            if success:
                try:
                    from config.redakt_filters_config import get_active_filters
                    filters = get_active_filters()
                    if filters:
                        marked = self._redakt_manager.apply_pass_filters(filters)
                        if marked > 0:
                            print(f"[ViewModel] Redakt filters: marked {marked} lines as passed")
                except Exception as e:
                    print(f"[ViewModel] Redakt filters apply error: {e}")
            
            # Сохранить данные в instance variables (избегаем lambda capture)
            self._redakt_load_result = {
                'success': success,
                'message': str(message),
                'count': int(count)
            }
            
            print(f"[ViewModel] Saved result, emitting signal...")
            
            self.redakt_loaded.emit(success, str(message), int(count))
            
            print(f"[ViewModel] Signal emitted")
            
            if success:
                self.status_message.emit(f"Redakt loaded: {count} lines")
            else:
                self.error_occurred.emit(str(message))
        except Exception as e:
            print(f"[ViewModel] Error in redakt load callback: {e}")
            import traceback
            traceback.print_exc()
    
    def clear_redakt(self) -> None:
        """Очистить редакт из памяти"""
        self._redakt_manager.clear()
        self.status_message.emit("Redakt cleared")

    def mark_redakt_used_as_passed(self) -> None:
        """Пометить использованные строки редакта как «пройденные» (новая страница / Scan)."""
        self._redakt_manager.mark_used_as_passed()

    def get_redakt_lines(self) -> List[str]:
        """Получить загруженные строки редакта"""
        return self._redakt_manager.lines
    
    def has_redakt(self) -> bool:
        """Проверить загружен ли редакт"""
        return len(self._redakt_manager.lines) > 0
    
    def paste_redakt_smart(self) -> None:
        """
        Умная вставка редакта (AI matching).
        Запускает worker для сопоставления OCR текста с редактом.
        """
        print("[Paste Redakt] paste_redakt_smart() entered")
        if not self.has_redakt():
            print("[Paste Redakt] abort: no redakt loaded")
            self.error_occurred.emit("No redakt loaded")
            return
        
        if self.bubble_count == 0:
            print("[Paste Redakt] abort: no bubbles")
            self.error_occurred.emit("No bubbles to paste redakt to")
            return
        
        # Проверка на конкурентные операции
        if self._any_worker_active():
            print("[Paste Redakt] abort: another operation in progress")
            self.error_occurred.emit("Another operation is in progress. Please wait.")
            return
        
        try:
            print("[Paste Redakt] creating RedaktMatchWorker (bubbles=%s, has_image=%s)" % (self.bubble_count, bool(self._current_image_path)))
            self.is_loading = True
            self.status_message.emit("Matching redakt to bubbles...")
            
            # Получить bubbles (нужны UI объекты для sync_with_bubbles)
            # TODO: Рефакторить RedaktManager для работы с BubbleData напрямую
            from UI.canvas.items import BubbleItem
            
            # Создать временные UI items для совместимости
            bubbles_for_sync = []
            for bubble_data in self._repository.get_all():
                # Создаём легковесную обёртку
                class BubbleWrapper:
                    def __init__(self, data):
                        self.bubble_data = data
                bubbles_for_sync.append(BubbleWrapper(bubble_data))
            
            # Создать worker (image_path и ocr_service — для OCR пустых баблов и для Perplexity)
            worker = RedaktMatchWorker(
                self._redakt_manager,
                bubbles_for_sync,
                image_path=self._current_image_path,
                ocr_service=self._ocr_service,
            )
            
            # Сохранить ссылку
            self._active_workers['redakt_match'] = worker
            
            # Подключить сигналы
            worker.finished.connect(self._on_redakt_match_finished)
            worker.error.connect(self._on_redakt_match_error)
            worker.progress.connect(self._on_redakt_match_progress)
            
            # Очистка после завершения
            worker.finished.connect(lambda: self._cleanup_worker('redakt_match'))
            worker.error.connect(lambda: self._cleanup_worker('redakt_match'))
            
            # Запустить
            print("[Paste Redakt] starting RedaktMatchWorker thread")
            worker.start()
            print("[Paste Redakt] worker.start() returned (thread running)")
            
        except Exception as e:
            print("[Paste Redakt] exception: %s" % e)
            self.error_occurred.emit(f"Smart paste failed: {e}")
            self.is_loading = False
    
    def _on_redakt_match_finished(self, result: dict):
        """Сопоставление редакта завершено"""
        print("[Paste Redakt] viewmodel: worker finished, success=%s, matched=%s" % (result.get('success'), result.get('matched_count', 0)))
        self.is_loading = False
        self.redakt_match_done.emit()
        if result['success']:
            self.status_message.emit(f"Matched {result['matched_count']} bubbles")
            self.bubbles_changed.emit(self._repository.get_all())
        else:
            self.error_occurred.emit(result['message'])
    
    def _on_redakt_match_error(self, error_msg: str):
        """Ошибка сопоставления редакта"""
        print("[Paste Redakt] viewmodel: worker error: %s" % error_msg)
        self.is_loading = False
        self.redakt_match_done.emit()
        self.error_occurred.emit(f"Match failed: {error_msg}")
    
    def _on_redakt_match_progress(self, current: int, total: int, status: str):
        """Прогресс сопоставления"""
        self.status_message.emit(f"Matching: {current}/{total}...")

    def paste_redakt_vector(self) -> None:
        """Вставка редакта через векторное сравнение (эмбеддинги)."""
        if not self.has_redakt():
            self.error_occurred.emit("No redakt loaded")
            return
        if self.bubble_count == 0:
            self.error_occurred.emit("No bubbles to paste redakt to")
            return
        if self._any_worker_active():
            self.error_occurred.emit("Another operation is in progress. Please wait.")
            return
        try:
            from utils.validation_engine import validation_engine
            self.is_loading = True
            self.status_message.emit("Vector matching...")
            bubbles_for_sync = []
            for bubble_data in self._repository.get_all():
                class BubbleWrapper:
                    def __init__(self, data):
                        self.bubble_data = data
                bubbles_for_sync.append(BubbleWrapper(bubble_data))
            worker = RedaktMatchWorkerVector(
                self._redakt_manager,
                bubbles_for_sync,
                validation_engine=validation_engine,
            )
            self._active_workers["redakt_match_vector"] = worker
            worker.finished.connect(self._on_redakt_match_finished)
            worker.error.connect(self._on_redakt_match_error)
            worker.progress.connect(self._on_redakt_match_progress)
            worker.finished.connect(lambda: self._cleanup_worker("redakt_match_vector"))
            worker.error.connect(lambda: self._cleanup_worker("redakt_match_vector"))
            worker.start()
        except Exception as e:
            self.error_occurred.emit(f"Vector paste failed: {e}")
            self.is_loading = False

    def remove_redakt_link(self, bubble_id: int, redakt_index: int) -> None:
        """Удалить связь: строка редакта и бабл больше не связаны."""
        if redakt_index < 0 or redakt_index >= len(self._redakt_manager.lines):
            return
        line = self._redakt_manager.lines[redakt_index]
        if line.get("matched_bubble_id") != bubble_id:
            return
        line["used"] = False
        line["matched_bubble_id"] = None
        for bubble_data in self._repository.get_all():
            if bubble_data.id == bubble_id:
                bubble_data.text_content = ""
                bubble_data.text_validated = False
                break
        self.bubbles_changed.emit(self._repository.get_all())

    def link_redakt_to_bubble(self, redakt_index: int, bubble_id: int) -> None:
        """Связать строку редакта с баблом (ручное связывание)."""
        if redakt_index < 0 or redakt_index >= len(self._redakt_manager.lines):
            return
        line = self._redakt_manager.lines[redakt_index]
        text = (line.get("text") or "").strip()
        if not text:
            return
        for bubble_data in self._repository.get_all():
            if bubble_data.id == bubble_id:
                line["used"] = True
                line["matched_bubble_id"] = bubble_id
                bubble_data.text_content = text
                bubble_data.text_validated = True
                self.bubbles_changed.emit(self._repository.get_all())
                return

    def add_redakt_line_top(self, text: str = "") -> None:
        """Добавить пустую строку редакта сверху (в начало списка)."""
        self._redakt_manager.add_line_top(text)
        self.redakt_lines_changed.emit()

    def add_redakt_line_bottom(self, text: str = "") -> None:
        """Добавить пустую строку редакта внизу (в конец списка)."""
        self._redakt_manager.add_line_bottom(text)
        self.redakt_lines_changed.emit()

    def add_redakt_line_above(self, index: int, text: str = "") -> None:
        """Вставить пустую строку редакта перед индексом index."""
        self._redakt_manager.insert_line(index, text)
        self.redakt_lines_changed.emit()

    def add_redakt_line_below(self, index: int, text: str = "") -> None:
        """Вставить пустую строку редакта после индекса index."""
        self._redakt_manager.insert_line(index + 1, text)
        self.redakt_lines_changed.emit()

    def edit_redakt_line(self, index: int, new_text: str) -> None:
        """Изменить текст строки редакта по индексу."""
        if 0 <= index < len(self._redakt_manager.lines):
            self._redakt_manager.set_line_text(index, new_text)
            self.redakt_lines_changed.emit()

    def mark_redakt_line_passed(self, index: int) -> None:
        """Пометить строку редакта как «пройденную» (красная в UI)."""
        if 0 <= index < len(self._redakt_manager.lines):
            self._redakt_manager.set_line_passed(index, True)
            self.redakt_lines_changed.emit()

    def set_redakt_line_passed(self, index: int, passed: bool) -> None:
        """Установить или снять пометку «пройдена» (красная в UI)."""
        if 0 <= index < len(self._redakt_manager.lines):
            self._redakt_manager.set_line_passed(index, passed)
            self.redakt_lines_changed.emit()

    def delete_redakt_line(self, index: int) -> None:
        """Удалить строку редакта по индексу. При необходимости сбрасываем связь с баблом."""
        if index < 0 or index >= len(self._redakt_manager.lines):
            return
        line = self._redakt_manager.lines[index]
        bubble_id = line.get("matched_bubble_id")
        if bubble_id is not None:
            for b in self._repository.get_all():
                if b.id == bubble_id:
                    b.text_content = ""
                    b.text_validated = False
                    break
        self._redakt_manager.remove_line(index)
        self.redakt_lines_changed.emit()
        if bubble_id is not None:
            self.bubbles_changed.emit(self._repository.get_all())

    def _on_redakt_load_error(self, error_msg: str):
        """Ошибка загрузки редакта"""
        try:
            self.is_loading = False
            print(f"[ViewModel] Redakt load error: {error_msg}")
            
            # Emit напрямую
            self.error_occurred.emit(f"Load failed: {str(error_msg)}")
        except Exception as e:
            print(f"[ViewModel] Error in redakt error callback: {e}")
    
    # === PERSISTENCE ===
    
    def _save_state(self) -> None:
        """Сохранить состояние в QSettings"""
        self._settings.setValue("current_page", self._current_page)
    
    def _restore_state(self) -> None:
        """Восстановить состояние из QSettings"""
        self._current_page = int(self._settings.value("current_page", 1))
    
    # === WORKER MANAGEMENT ===
    
    def _any_worker_active(self) -> bool:
        """Проверить, активен ли какой-либо worker"""
        return any(
            worker is not None and worker.isRunning() 
            for worker in self._active_workers.values()
        )
    
    def _cleanup_worker(self, worker_name: str):
        """Очистить ссылку на worker"""
        if worker_name in self._active_workers:
            worker = self._active_workers[worker_name]
            if worker:
                worker.quit()
                worker.wait()
            self._active_workers[worker_name] = None
    
    def _cancel_all_workers(self):
        """Отменить все активные workers"""
        for name, worker in self._active_workers.items():
            if worker and worker.isRunning():
                print(f"[ViewModel] Cancelling worker: {name}")
                worker.cancel()
                worker.quit()
                worker.wait(1000)  # Wait max 1 second
                self._active_workers[name] = None
    
    def cleanup(self) -> None:
        """Освободить ресурсы"""
        # Отменить все активные workers
        self._cancel_all_workers()
        
        # Очистить OCR service
        try:
            self._ocr_service.cleanup()
        except:
            pass
