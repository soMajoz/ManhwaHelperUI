# -*- coding: utf-8 -*-
"""
Main ViewModel (MVVM Pattern)
Управляет состоянием и бизнес-логикой UI, отделяя от View
Принцип: Separation of Concerns - разделение UI и логики
"""

import os
from typing import List, Optional, Callable
from PyQt6.QtCore import QObject, pyqtSignal, QSettings, QTimer, QMutex


from utils.types_struct import BubbleData
from application.services import DetectionService, OCRService, ExportService
from application.services.psd_folder_service import PSDFolderService
from application.services.folder_session_store import FolderSessionStore
from application.services.export_psd_folder_service import ExportPSDFolderService
from core.repositories import InMemoryBubbleRepository
from utils.redakt_manager import RedaktManager
from UI.canvas.enums import AppMode
from utils.debug_log import debug_log

# Workers для фоновых операций
from UI.workers import (
    DetectionWorker,
    ScanWorker,
    OCRWorker,
    ExportWorker,
    RedaktLoadWorker,
    RedaktMatchWorkerVector,
    LanguageChangeWorker,
    PSDFolderWorker,
    ExportPSDFolderWorker,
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
    error_occurred = pyqtSignal(str)  # Общая ошибка
    
    # Scan-specific signals
    scan_started = pyqtSignal()  # Начало сканирования
    scan_finished = pyqtSignal(list)  # Завершение сканирования (список bubbles)
    scan_error = pyqtSignal(str)  # Ошибка сканирования
    
    # Redakt signals
    redakt_loaded = pyqtSignal(bool, str, int)  # success, message, count
    redakt_match_done = pyqtSignal(bool)  # завершение Paste Redakt — успех или ошибка (True/False)
    redakt_lines_changed = pyqtSignal()  # список строк редакта изменён (добавление/редактирование/удаление)
    
    # Export
    export_finished = pyqtSignal(int)  # count — завершение экспорта в PS

    # PSD Folder Mode signals
    psd_folder_load_started = pyqtSignal()          # начало загрузки папки
    psd_folder_load_finished = pyqtSignal(str)      # combined_png_path — загрузка завершена
    psd_folder_load_error = pyqtSignal(str)         # ошибка загрузки папки
    psd_folder_export_finished = pyqtSignal(int)    # count — экспорт в PSD завершён
    app_mode_changed = pyqtSignal(object)           # AppMode — режим изменён

    # Photoshop State Signals
    documents_changed = pyqtSignal(list) # [{'id':, 'name':, 'title':}]
    active_document_changed = pyqtSignal(str) # doc_id or None
    active_document_preview_ready = pyqtSignal(str) # Path to preview image
    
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
        
        # Photoshop State
        self._ps_documents = []
        self._active_document_id = None

        # PSD Folder Mode state
        self._app_mode: AppMode = AppMode.PS_CONNECTED
        self._psd_folder_service: Optional[PSDFolderService] = None
        self._export_psd_folder_service: Optional[ExportPSDFolderService] = None
        self._folder_session_store: Optional[FolderSessionStore] = None
        self._psd_combined_image_path: Optional[str] = None
        self._psd_folder_output_dir: Optional[str] = None
        self._export_psd_debug_txt_enabled = True
        self._ocr_total = 0
        self._ocr_processed = 0
        self._ocr_removed = 0
        self._ocr_recognized = 0

        # Background Workers (флаги безопасности)
        self._active_workers = {
            'detection': None,
            'ocr': None,
            'export': None,
            'redakt_load': None,
            'redakt_match_vector': None,
            'language_change': None,
            'psd_folder': None,
        }
        self._photoshop_poll_suspend_count = 0

        # FIX (0xC0000005): callback для удаления бабла с canvas из главного потока.
        # Регистрируется из MainWindow после инициализации UI.
        # Вызывается из _on_bubble_ocr_done когда OCR определяет бабл как невалидный.
        self._canvas_remove_callback = None  # type: Callable[[int], None] | None
        
        self._poll_timer = QTimer(self)
        self._poll_timer.timeout.connect(self._poll_photoshop_state)
        self._poll_timer.start(1000)

        
        # Service Access Serialization (Fix 0xC0000005)
        self._ocr_mutex = QMutex()
        self._validation_mutex = QMutex()


        
        
        # UI Update Debouncing (0xC0000005 Fix)
        self._pending_bubble_updates = set() # Set of bubble_ids that need updating
        self._bubbles_update_timer = QTimer(self)
        self._bubbles_update_timer.setInterval(50) # 50ms pulse for near-instant responsiveness
        self._bubbles_update_timer.setSingleShot(True)
        self._bubbles_update_timer.timeout.connect(self._on_bubbles_update_timeout)
        self._session_autosave_timer = QTimer(self)
        self._session_autosave_timer.setInterval(1000)
        self._session_autosave_timer.setSingleShot(True)
        self._session_autosave_timer.timeout.connect(lambda: self.save_current_session(autosave=True))
        self._viewport_state_provider = None
        self._restored_viewport_state = {}
        self.redakt_lines_changed.connect(self._schedule_session_autosave)
        self.bubbles_changed.connect(lambda _: self._schedule_session_autosave())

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
        Начать сканирование.
        - PS_CONNECTED: скриншот Photoshop → детекция (ScanWorker)
        - PSD_FOLDER:   детекция на уже загруженном объединённом PNG (DetectionWorker)
        """
        if self._any_worker_active():
            self.error_occurred.emit("Another operation is in progress. Please wait.")
            return

        if self._app_mode == AppMode.PSD_FOLDER:
            self._start_scan_psd_folder()
            return

        # --- Стандартный PS-режим ---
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

    def _start_scan_psd_folder(self) -> None:
        """
        Запустить детекцию в режиме PSD Folder (без Photoshop).
        Использует объединённый PNG, созданный при загрузке папки.
        """
        if not self._psd_combined_image_path or not os.path.exists(self._psd_combined_image_path):
            self.error_occurred.emit(
                "No PSD folder loaded. Please load a PSD folder first."
            )
            return

        try:
            self.scan_started.emit()
            self.is_loading = True
            self.status_message.emit("Running detection on combined PSD scan...")

            worker = DetectionWorker(self._detection_service, self._psd_combined_image_path)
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

    # ------------------------------------------------------------------
    # PSD Folder Mode: загрузка папки
    # ------------------------------------------------------------------

    @property
    def app_mode(self) -> AppMode:
        return self._app_mode

    def set_app_mode(self, mode: AppMode) -> None:
        """Переключить режим приложения."""
        if self._app_mode == mode:
            return
        self._app_mode = mode
        self.app_mode_changed.emit(mode)
        print(f"[ViewModel] App mode -> {mode.name}")

    def load_psd_folder(self, folder_path: str) -> None:
        """
        Загрузить папку PSD-файлов в фоновом потоке.
        По завершении emits psd_folder_load_finished(combined_png_path).
        """
        if self._any_worker_active():
            self.error_occurred.emit("Another operation is in progress. Please wait.")
            return

        # Очистить предыдущую сессию
        if self._psd_folder_service:
            self.close_current_session(autosave=True)

        self._psd_folder_service = PSDFolderService()
        self._folder_session_store = FolderSessionStore(folder_path)
        self._export_psd_folder_service = ExportPSDFolderService(
            self._psd_folder_service,
            write_debug_txt=self._export_psd_debug_txt_enabled,
        )
        self._psd_folder_output_dir = os.path.join(folder_path, "exported")

        self.psd_folder_load_started.emit()
        self.is_loading = True
        self.status_message.emit("Loading PSD folder...")

        worker = PSDFolderWorker(folder_path, self._psd_folder_service)
        self._active_workers['psd_folder'] = worker

        worker.progress.connect(self.status_message.emit)
        worker.finished.connect(self._on_psd_folder_load_finished)
        worker.error.connect(self._on_psd_folder_load_error)
        worker.finished.connect(lambda _: self._cleanup_worker('psd_folder'))
        worker.error.connect(lambda _: self._cleanup_worker('psd_folder'))

        worker.start()

    def _on_psd_folder_load_finished(self, combined_png_path: str) -> None:
        """Папка PSD загружена — сохранить путь и уведомить MainWindow."""
        self._psd_combined_image_path = combined_png_path
        self._current_image_path = combined_png_path
        self.is_loading = False
        restored_count = self._restore_folder_session_if_valid()
        pages_count = len(self._psd_folder_service.pages) if self._psd_folder_service else 0
        if restored_count:
            self.status_message.emit(
                f"PSD folder loaded: {pages_count} pages. Restored {restored_count} saved bubbles."
            )
        else:
            self.status_message.emit(
                f"PSD folder loaded: {pages_count} pages. Press Scan to detect bubbles."
            )
        self.psd_folder_load_finished.emit(combined_png_path)
        if restored_count:
            self.bubbles_changed.emit(self._repository.get_all())
            self.redakt_lines_changed.emit()

    def _on_psd_folder_load_error(self, error_msg: str) -> None:
        """Ошибка загрузки папки PSD."""
        self.is_loading = False
        self.psd_folder_load_error.emit(error_msg)
        self.error_occurred.emit(f"PSD folder load failed: {error_msg}")

    # ------------------------------------------------------------------
    # PSD Folder Mode: экспорт в PSD
    # ------------------------------------------------------------------

    def export_to_psd_folder(self, bubble_ids: Optional[List[int]] = None) -> None:
        """
        Экспортировать баблы обратно в PSD-файлы (PSD Folder Mode).
        Использует Photoshop COM/JSX — перезаписывает оригинальные файлы.
        """
        if self._any_worker_active():
            self.error_occurred.emit("Another operation is in progress. Please wait.")
            return

        if not self._export_psd_folder_service:
            self.error_occurred.emit("PSD folder not loaded. Cannot export.")
            return

        if bubble_ids:
            bubbles = [self._repository.get_by_id(bid) for bid in bubble_ids if self._repository.get_by_id(bid)]
        else:
            bubbles = self._repository.get_all()

        if not bubbles:
            self.psd_folder_export_finished.emit(0)
            return

        preset_name = self._settings.value("preset_style", "") or None

        self.save_current_session(autosave=True)
        self.is_loading = True
        self.status_message.emit(f"Exporting {len(bubbles)} bubbles to PSD files (via Photoshop)...")

        worker = ExportPSDFolderWorker(
            bubbles,
            self._export_psd_folder_service,
            preset_name=preset_name,
        )
        self._active_workers['export'] = worker

        worker.progress.connect(self.status_message.emit)
        worker.finished.connect(self._on_psd_folder_export_finished)
        worker.error.connect(self._on_psd_folder_export_error)
        worker.finished.connect(lambda _: self._cleanup_worker('export'))
        worker.error.connect(lambda _: self._cleanup_worker('export'))

        worker.start()

    def _on_psd_folder_export_finished(self, count: int) -> None:
        self.is_loading = False
        self.status_message.emit(f"PSD export complete: {count} bubbles written to original PSD files.")
        self.save_current_session(autosave=True)
        self.psd_folder_export_finished.emit(count)

    def _on_psd_folder_export_error(self, error_msg: str) -> None:
        self.is_loading = False
        self.error_occurred.emit(f"PSD export failed: {error_msg}")
    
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
        self._schedule_session_autosave()
        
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
        self._ocr_total = len(bubbles or [])
        self._ocr_processed = 0
        self._ocr_removed = 0
        self._ocr_recognized = 0

        # Показать сообщение о первой инициализации OCR
        self.status_message.emit("Starting OCR (initializing models on first use)...")

        # Создать worker.
        # FIX: repository НЕ передаётся воркеру — мутация репо из фонового потока
        # не является потокобезопасной. Воркер отправляет только примитивы (id, text).
        worker = OCRWorker(
            self._ocr_service,
            bubbles,
            image_path,
            service_mutex=self._ocr_mutex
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
        self.status_message.emit(
            f"OCR complete: {self._ocr_recognized} recognized, "
            f"{self._ocr_removed} removed, {self._ocr_total} processed"
        )
        self.bubbles_changed.emit(self._repository.get_all())
        self.is_loading = False
    
    def _on_ocr_error(self, error_msg: str):
        """Ошибка OCR"""
        self.status_message.emit(f"OCR failed: {error_msg}")
        self.error_occurred.emit(f"OCR failed: {error_msg}")
        self.is_loading = False
    
    def _on_ocr_progress(self, current: int, total: int, status: str):
        """Прогресс OCR"""
        normalized_status = (status or "").strip()
        if normalized_status.lower().startswith("ocr:"):
            normalized_status = normalized_status[4:].strip()
        if total <= 0:
            self.status_message.emit(normalized_status or "OCR...")
            return
        prefix = f"OCR: {min(current, total)}/{total}"
        if normalized_status:
            self.status_message.emit(f"{prefix} - {normalized_status}")
        else:
            self.status_message.emit(f"{prefix}...")
    
    def _on_bubble_ocr_done(self, bubble_id: int, text: str):
        """
        OCR одного bubble завершён. Вызывается в главном потоке.

        FIX: принимает (bubble_id: int, text: str) вместо (bubble_object, text),
        чтобы избежать use-after-free при удалении бабла во время OCR (0xC0000005).

        Если text == '' — бабл не содержит текста / детекция невалидна.
        Удаляем его через репозиторий и canvas-callback (если бабл ещё существует).
        """
        bubble = self._repository.get_by_id(bubble_id)
        if bubble is None:
            # Бабл уже был удалён пользователем вручную во время OCR — ничего не делаем.
            return

        self._ocr_processed += 1

        if not text:
            # Невалидный бабл: удаляем из репозитория в главном потоке (thread-safe)
            self._repository.remove(bubble_id)
            self._ocr_removed += 1
            self.status_message.emit(
                f"OCR: removed detection {bubble_id} "
                f"({self._ocr_processed}/{self._ocr_total})"
            )
            # Уведомляем canvas через зарегистрированный callback (если он доступен)
            if self._canvas_remove_callback is not None:
                try:
                    self._canvas_remove_callback(bubble_id)
                except Exception as e:
                    print(f"[ViewModel] _on_bubble_ocr_done: canvas remove failed: {e}")
        else:
            # Обновляем текст бабла в репозитории
            bubble.text_content = text
            self._repository.update(bubble)
            self._ocr_recognized += 1
    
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
    
    def start_export(self, bubble_ids: Optional[List[int]] = None) -> None:
        """
        Начать экспорт.
        - PS_CONNECTED: экспорт в открытый Photoshop
        - PSD_FOLDER:   экспорт в PSD-файлы на диске
        """
        if self._should_use_psd_folder_export():
            self.export_to_psd_folder(bubble_ids=bubble_ids)
            return
        self.export_to_photoshop(bubble_ids=bubble_ids)

    def _should_use_psd_folder_export(self) -> bool:
        """Prefer PSD-folder export whenever a folder page map is loaded.

        The mode button is UI state; the page map is the data contract. If they
        ever desync, sending global stitched-page coordinates to the regular
        Photoshop export places text far outside the intended PSD page.
        """
        if self._app_mode == AppMode.PSD_FOLDER:
            return True
        service = getattr(self, "_psd_folder_service", None)
        return bool(service is not None and getattr(service, "pages", None))
    
    def export_to_photoshop(self, bubble_ids: Optional[List[int]] = None) -> int:
        """
        Экспортировать bubbles в Photoshop.
        ВАЖНО: Выполняется в главном потоке, т.к. Photoshop COM (win32com) требует STA
        и вызов DoJavaScript из worker-потока приводит к крашу 0xC0000409.
        """
        if self._should_use_psd_folder_export():
            self.export_to_psd_folder(bubble_ids=bubble_ids)
            return 0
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
                self.status_message.emit("Exporting to Photoshop (default)...")
            
            # Отложить на следующую итерацию event loop — выполняем в главном потоке
            from PyQt6.QtCore import QTimer
            QTimer.singleShot(0, lambda: self._run_export_on_main_thread(preset_name or None, bubble_ids))
            return 0
        except Exception as e:
            self.error_occurred.emit(f"Export failed: {e}")
            self.is_loading = False
            return 0
    
    def _run_export_on_main_thread(self, preset_name: Optional[str], bubble_ids: Optional[List[int]] = None) -> None:
        """
        Запустить экспорт через subprocess в worker.
        Photoshop COM может крашить процесс (0xC0000409) — subprocess изолирует краш.
        """
        print("[ViewModel] Preparing export worker...")
        
        try:
            if bubble_ids:
                 # Fetch fresh objects by IDs to ensure latest data
                 bubbles = [self._repository.get_by_id(bid) for bid in bubble_ids if self._repository.get_by_id(bid)]
                 print(f"[ViewModel] Export: Fetched {len(bubbles)} fresh bubbles by ID.")
            else:
                 bubbles = self._repository.get_all()
                 print(f"[ViewModel] Export: Fetched all {len(bubbles)} bubbles from repo.")

            if not bubbles:
                self._on_export_finished(0)
                return
            
            # Debug logs
            for b in bubbles:
                 print(f"   [Export Debug] ID={b.id}, Text='{str(b.text_content)[:20]}...', Class={b.class_name}")

            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            worker = ExportWorker(bubbles, preset_name=preset_name, project_root=project_root)
            self._active_workers["export"] = worker
            worker.progress.connect(self._on_export_progress)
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
        self.status_message.emit(f"Export failed: {error_msg}")
        self.error_occurred.emit(f"Export failed: {error_msg}")
        self.is_loading = False
    
    def _on_export_progress(self, message: str):
        """Прогресс экспорта"""
        self.status_message.emit(message or "Exporting...")
    
    def add_bubble(self, bubble: BubbleData) -> None:
        """Добавить новый bubble (вызывается из canvas при создании)."""
        self._repository.add(bubble)
        self._schedule_session_autosave()
        # НЕ эмитим bubbles_changed — canvas уже добавил элемент (иначе set_bubbles перезапишет canvas)
    
    def update_bubble(self, bubble: BubbleData) -> None:
        """Обновить существующий bubble"""
        self._repository.update(bubble)
        self.bubbles_changed.emit(self.bubbles)
        self._schedule_session_autosave()
    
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
        if added or updated:
            self._schedule_session_autosave()
    
    def set_bubble_text(self, bubble_id: int, text: str) -> None:
        """Задать текст бабла (ручная правка / ввод с ПКМ)."""
        bubble = self._repository.get_by_id(bubble_id)
        if bubble is None:
            return
        bubble.text_content = str(text or "").strip()
        
        # If manual edit on non-redakt text, update original_text so future redakt apply/revert works correctly
        if not bubble.text_validated:
             bubble.original_text = bubble.text_content
             
        self._repository.update(bubble)
        self._schedule_session_autosave()
        # Не эмитим bubbles_changed — данные те же объекты, что и на канвасе; панель редакта обновит главное окно при необходимости

    def remove_bubble(self, bubble_id: int) -> None:
        """Удалить bubble (вызывается из canvas при удалении). Снять связь с редакт-строками.

        FIX (0xC0000005 follow-up): идемпотентен — если бабл уже удалён (например OCR
        удалил его через _on_bubble_ocr_done до того как canvas вызвал этот callback),
        просто пропускаем без исключения.
        """
        if self._repository.get_by_id(bubble_id) is not None:
            self._repository.remove(bubble_id)
        else:
            # Уже удалён (например OCR удалил раньше) — это норма, просто логируем
            print(f"[ViewModel] remove_bubble: bubble {bubble_id} not in repo — already removed, skipping")
        # Снять подсветку «соотнесённая» у строк редакта, привязанных к этому баблу
        if self._redakt_manager and self._redakt_manager.lines:
            for line in self._redakt_manager.lines:
                if line.get("matched_bubble_id") == bubble_id:
                    line["used"] = False
                    line["matched_bubble_id"] = None
        self._schedule_session_autosave()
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
                
                # Reset update debouncer (0xC0000005 safety)
                self._bubbles_update_timer.stop()
                self._pending_bubble_updates.clear()
                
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
    
    # === PHOTOSHOP STATE SYNC ===
    
    @property
    def ps_documents(self) -> List[dict]:
        return self._ps_documents
        
    @property
    def active_document_id(self) -> Optional[int]:
        return self._active_document_id
    
    def _poll_photoshop_state(self):
        """Periodically sync with Photoshop state."""
        if self._app_mode == AppMode.PSD_FOLDER or getattr(self, "_photoshop_poll_suspend_count", 0) > 0:
            return

        # Skip if heavy operation is running
        if self._any_worker_active() or self.is_loading:
            return

        try:
            ps_bridge = self._export_service._ps_bridge
            
            # 1. Get open documents
            docs = ps_bridge.get_open_documents()
            
            # Debug: Force print first time or if empty
            if not self._ps_documents and docs:
                 print(f"[ViewModel] First population of documents: {len(docs)}")

            # Check if list changed (simple comparison)
            # Serialize for comparison to avoid deep diff issues if dicts are recreated
            import json
            current_docs_json = json.dumps(docs, sort_keys=True)
            prev_docs_json = json.dumps(self._ps_documents, sort_keys=True)
            
            if current_docs_json != prev_docs_json:
                print(f"[ViewModel] Documents changed: {len(self._ps_documents)} -> {len(docs)}")
                # print(f"New docs: {current_docs_json}")
                self._ps_documents = docs
                self.documents_changed.emit(docs)
            
            # 2. Get active active document
            active = ps_bridge.get_active_document()
            active_id = active['id'] if active else None
            
            if self._active_document_id != active_id:
                print(f"[ViewModel] Active doc changed: {self._active_document_id} -> {active_id}")
                self._active_document_id = active_id
                self.active_document_changed.emit(str(active_id) if active_id else "")
                
                if active_id:
                     print(f"[ViewModel] Active document changed to: {active.get('name')} (ID: {active_id})")
                     # self._update_active_document_preview()
                
                # Force update tabs if active changed but docs didn't (edge case)
                # This ensures tabs are refreshed even if documents_changed missed something
                if not docs and active_id:
                     # Retry getting docs if we have active ID but no docs list (sync issue)
                     print("[ViewModel] Active ID exists but doc list empty, retrying docs...")
                     docs = ps_bridge.get_open_documents()
                     if docs:
                         self._ps_documents = docs
                         self.documents_changed.emit(docs)

        except Exception as e:
            print(f"[ViewModel] Polling error: {e}")

    def suspend_photoshop_polling(self, reason: str = "") -> None:
        """Pause Photoshop COM polling while an external worker is busy."""
        current = getattr(self, "_photoshop_poll_suspend_count", 0)
        self._photoshop_poll_suspend_count = max(0, current) + 1
        if reason:
            print(f"[ViewModel] Photoshop polling suspended: {reason}")

    def resume_photoshop_polling(self, reason: str = "") -> None:
        """Resume Photoshop COM polling after an external worker finishes."""
        current = getattr(self, "_photoshop_poll_suspend_count", 0)
        self._photoshop_poll_suspend_count = max(0, current - 1)
        if reason:
            print(f"[ViewModel] Photoshop polling resumed: {reason}")

    def _update_active_document_preview(self):
        """Update the preview for the active document."""
        try:
            ps_bridge = self._export_service._ps_bridge
            preview_path = ps_bridge.get_active_document_preview()
            if preview_path:
                self.active_document_preview_ready.emit(preview_path)
        except Exception as e:
            print(f"[ViewModel] Failed to update preview: {e}")

    def activate_document(self, doc_id: int) -> None:
        """Activate a specific document by ID."""
        try:
            ps_bridge = self._export_service._ps_bridge
            if ps_bridge.activate_document_by_id(doc_id):
                self._active_document_id = doc_id
                self.active_document_changed.emit(str(doc_id))
                # self._update_active_document_preview()
                
                # Clear bubbles on switch (same behavior as old page navigation)
                self._repository.clear()
                self.bubbles_changed.emit([])
            else:
                self.error_occurred.emit("Failed to activate document")
        except Exception as e:
            self.error_occurred.emit(f"Activation failed: {e}")

    # === QUERIES ===
    
    def sync_from_collected_data(self, updates: List[dict]) -> None:
        """
        Синхронизировать данные из Canvas (координаты, размеры, computed_leading и т.д.)
        в репозиторий перед экспортом.
        """
        if not updates:
            return

        count = 0
        for data in updates:
            bubble_id = data.get('id')
            if bubble_id is None:
                continue
                
            bubble = self._repository.get_by_id(bubble_id)
            if bubble:
                # Обновляем геометрию
                if 'x' in data: bubble.x = data['x']
                if 'y' in data: bubble.y = data['y']
                if 'w' in data: bubble.w = data['w']
                if 'h' in data: bubble.h = data['h']
                
                # Обновляем класс и текст (важно для Paste Redakt)
                if 'class_name' in data: bubble.class_name = data['class_name']
                if 'text_content' in data: bubble.text_content = data['text_content']
                if 'original_text' in data: bubble.original_text = data['original_text']
                if 'class_id' in data: bubble.class_id = data['class_id']
                if 'confidence' in data: bubble.confidence = data['confidence']
                if 'text_validated' in data: bubble.text_validated = data['text_validated']

                # Обновляем вычисленные параметры (Layout)
                if 'computed_leading' in data:
                    bubble.computed_leading = data['computed_leading']
                if 'computed_font_size' in data:
                    bubble.computed_font_size = data['computed_font_size']
                if 'auto_centered_coords' in data:
                    bubble.auto_centered_coords = data['auto_centered_coords']
                    
                count += 1
        
        if count > 0:
            print(f"[ViewModel] Synced {count} bubbles from canvas updates")
    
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
        """Очистить редакт из памяти и восстановить оригинальный текст баблов."""
        self._redakt_manager.clear()
        
        # Restore original text for all bubbles
        bubbles = self._repository.get_all()
        changed = False
        for bubble in bubbles:
            if bubble.text_validated: # Was potentially modified by Redakt
                if bubble.original_text is not None:
                    bubble.text_content = bubble.original_text
                    # bubble.original_text = None # Optional: keep it or clear it? Clearning it resets state completely.
                    # Let's keep it consistent: we revert to state before redakt.
                    # Ideally we might want to keep original_text if it was manually edited?
                    # But "Clear Redakt" implies resetting redakt application.
                else:
                    # If for some reason original_text is missing but it was validated,
                    # we might want to keep current content or clear it?
                    # Current logic: validated=True implies it came from redakt.
                    # If we don't have original, we can't restore.
                    pass 
                
                bubble.text_validated = False
                changed = True
        
        if changed:
            self.bubbles_changed.emit(bubbles)
            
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

    def set_export_psd_debug_txt_enabled(self, enabled: bool) -> None:
        """Включить или выключить создание debug TXT при PSD export."""
        self._export_psd_debug_txt_enabled = bool(enabled)
        if self._export_psd_folder_service is not None:
            self._export_psd_folder_service.set_write_debug_txt(self._export_psd_debug_txt_enabled)

    def apply_formed_bubbles(self, bubbles: list) -> int:
        """Принять результаты Form Text из worker и обновить repository по ID."""
        updated = 0
        for bubble in bubbles:
            data = getattr(bubble, "bubble_data", bubble)
            bubble_id = getattr(data, "id", None)
            if bubble_id is None or self._repository.get_by_id(bubble_id) is None:
                continue
            self._repository.update(data)
            updated += 1
        if updated:
            self.bubbles_changed.emit(self._repository.get_all())
        return updated
    
    def _on_redakt_match_finished(self, result: dict):
        """Сопоставление редакта завершено"""
        print("[Paste Redakt] viewmodel: worker finished, success=%s, matched=%s" % (result.get('success'), result.get('matched_count', 0)))
        self.is_loading = False
        self.redakt_match_done.emit(result.get('success', False))
        if result['success']:
            self.status_message.emit(f"Matched {result['matched_count']} bubbles")
            self.bubbles_changed.emit(self._repository.get_all())
        else:
            self.error_occurred.emit(result['message'])
    
    def _on_redakt_match_error(self, error_msg: str):
        """Ошибка сопоставления редакта"""
        print("[Paste Redakt] viewmodel: worker error: %s" % error_msg)
        self.is_loading = False
        self.redakt_match_done.emit(False)
        self.error_occurred.emit(f"Match failed: {error_msg}")
    
    def _on_redakt_match_progress(self, current: int, total: int, status: str):
        """Прогресс сопоставления"""
        self.status_message.emit(f"{status} ({current}/{total})")

    def paste_redakt_vector(self) -> None:
        """Вставка редакта через векторное сравнение (эмбеддинги)."""
        if not self.has_redakt():
            self.error_occurred.emit("No redakt loaded")
            self.redakt_match_done.emit(False)
            return
        if self.bubble_count == 0:
            self.error_occurred.emit("No bubbles to paste redakt to")
            self.redakt_match_done.emit(False)
            return
        if self._any_worker_active():
            self.error_occurred.emit("Another operation is in progress. Please wait.")
            self.redakt_match_done.emit(False)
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
                validation_mutex=self._validation_mutex,
            )


            self._active_workers["redakt_match_vector"] = worker
            # Подключить сигналы
            worker.finished.connect(self._on_redakt_match_finished)
            worker.error.connect(self._on_redakt_match_error)
            worker.progress.connect(self._on_redakt_match_progress)
            worker.match_done_batch.connect(self._on_match_done_batch)
            
            # Очистка после завершения
            worker.finished.connect(lambda: self._cleanup_worker("redakt_match_vector"))
            worker.error.connect(lambda: self._cleanup_worker("redakt_match_vector"))

            worker.start()
        except Exception as e:
            self.error_occurred.emit(f"Vector paste failed: {e}")
            self.is_loading = False
            self.redakt_match_done.emit(False)

    def _rebuild_bubble_text_from_redakt_links(self, bubble_id: int) -> bool:
        """Пересобрать текст бабла из всех связанных redakt-строк или вернуть original_text."""
        bubble_data = self._repository.get_by_id(bubble_id)
        if bubble_data is None:
            return False

        linked_texts = []
        for line in self._redakt_manager.lines:
            if line.get("passed"):
                continue
            if line.get("matched_bubble_id") != bubble_id:
                continue
            text = str(line.get("text") or "").strip()
            if text:
                linked_texts.append(text)

        if linked_texts:
            if bubble_data.original_text is None:
                bubble_data.original_text = bubble_data.text_content
            bubble_data.text_content = "\n".join(linked_texts)
            bubble_data.text_validated = True
        else:
            bubble_data.text_content = bubble_data.original_text or ""
            bubble_data.text_validated = False

        self._repository.update(bubble_data)
        return True

    def remove_redakt_link(self, bubble_id: int, redakt_index: int) -> None:
        """
        Удалить связь: строка редакта и бабл больше не связаны.
        Если к баблу привязаны другие строки, текст бабла обновляется (объединяется), а не очищается.
        """
        if redakt_index < 0 or redakt_index >= len(self._redakt_manager.lines):
            return
        line = self._redakt_manager.lines[redakt_index]
        if line.get("matched_bubble_id") != bubble_id:
            return

        line["used"] = False
        line["passed"] = False
        line["matched_bubble_id"] = None
        self._rebuild_bubble_text_from_redakt_links(bubble_id)
        self.bubbles_changed.emit(self._repository.get_all())

    def remove_redakt_links(self, indices: List[int]) -> int:
        """Удалить связи у нескольких строк редакта."""
        unique_indices = sorted({int(i) for i in indices if 0 <= int(i) < len(self._redakt_manager.lines)})
        if not unique_indices:
            return 0

        affected_bubbles = set()
        removed = 0
        for index in unique_indices:
            line = self._redakt_manager.lines[index]
            bubble_id = line.get("matched_bubble_id")
            if bubble_id is None:
                continue
            line["used"] = False
            line["passed"] = False
            line["matched_bubble_id"] = None
            affected_bubbles.add(bubble_id)
            removed += 1

        for bubble_id in affected_bubbles:
            self._rebuild_bubble_text_from_redakt_links(bubble_id)

        if affected_bubbles:
            self.bubbles_changed.emit(self._repository.get_all())
        if removed:
            self.redakt_lines_changed.emit()
        return removed

    def link_redakt_to_bubble(self, redakt_index: int, bubble_id: int) -> None:
        """Связать строку редакта с баблом (ручное связывание)."""
        if redakt_index < 0 or redakt_index >= len(self._redakt_manager.lines):
            return
        line = self._redakt_manager.lines[redakt_index]
        text = (line.get("text") or "").strip()
        if not text:
            return
        previous_bubble_id = line.get("matched_bubble_id")
        # Лог перед попыткой связать строку и бабл
        file_debug_log = None
        try:
            from utils.debug_log import debug_log as file_debug_log
        except Exception:
            pass
        if file_debug_log is not None:
            try:
                file_debug_log(
                    "MainViewModel.link_redakt_to_bubble",
                    f"entry redakt_index={redakt_index} bubble_id={bubble_id} "
                    f"text_preview={(text[:80] if len(text) > 80 else text)!r}"
                )
            except Exception:
                pass
        for bubble_data in self._repository.get_all():
            if bubble_data.id == bubble_id:
                # Save original text if not already saved
                if bubble_data.original_text is None:
                    bubble_data.original_text = bubble_data.text_content

                # Manual link is one-to-one for a bubble: detach any previous
                # redakt line already linked to this bubble before attaching a new one.
                for index, other_line in enumerate(self._redakt_manager.lines):
                    if index == redakt_index:
                        continue
                    if other_line.get("matched_bubble_id") != bubble_id:
                        continue
                    other_line["used"] = False
                    other_line["matched_bubble_id"] = None

                line["used"] = True
                line["passed"] = False
                line["matched_bubble_id"] = bubble_id
                self._rebuild_bubble_text_from_redakt_links(bubble_id)
                if previous_bubble_id is not None and previous_bubble_id != bubble_id:
                    self._rebuild_bubble_text_from_redakt_links(previous_bubble_id)
                if file_debug_log is not None:
                    try:
                        file_debug_log(
                            "MainViewModel.link_redakt_to_bubble",
                            f"before_emit bubble_id={bubble_id} "
                            f"class={bubble_data.class_name} "
                            f"rect=({bubble_data.x},{bubble_data.y},{bubble_data.w},{bubble_data.h})"
                        )
                    except Exception:
                        pass
                self._emit_bubbles_changed_debounced()
                if file_debug_log is not None:
                    try:
                        file_debug_log(
                            "MainViewModel.link_redakt_to_bubble",
                            f"after_emit bubble_id={bubble_id}"
                        )
                    except Exception:
                        pass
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

    def set_redakt_lines_passed(self, indices: List[int], passed: bool) -> int:
        """Установить или снять пометку у нескольких строк редакта."""
        unique_indices = sorted({int(i) for i in indices if 0 <= int(i) < len(self._redakt_manager.lines)})
        if not unique_indices:
            return 0

        updated = 0
        for index in unique_indices:
            self._redakt_manager.set_line_passed(index, passed)
            updated += 1

        if updated:
            self.redakt_lines_changed.emit()
        return updated

    def delete_redakt_line(self, index: int) -> None:
        """Удалить строку редакта по индексу. При необходимости сбрасываем связь с баблом."""
        if index < 0 or index >= len(self._redakt_manager.lines):
            return
        line = self._redakt_manager.lines[index]
        bubble_id = line.get("matched_bubble_id")
        self._redakt_manager.remove_line(index)
        if bubble_id is not None:
            self._rebuild_bubble_text_from_redakt_links(bubble_id)
            self.bubbles_changed.emit(self._repository.get_all())
        self.redakt_lines_changed.emit()

    def delete_redakt_lines(self, indices: List[int]) -> int:
        """Удалить несколько строк редакта с корректным пересчётом связей."""
        unique_indices = sorted(
            {int(i) for i in indices if 0 <= int(i) < len(self._redakt_manager.lines)},
            reverse=True,
        )
        if not unique_indices:
            return 0

        affected_bubbles = set()
        deleted = 0
        for index in unique_indices:
            if index >= len(self._redakt_manager.lines):
                continue
            line = self._redakt_manager.lines[index]
            bubble_id = line.get("matched_bubble_id")
            if bubble_id is not None:
                affected_bubbles.add(bubble_id)
            self._redakt_manager.remove_line(index)
            deleted += 1

        for bubble_id in affected_bubbles:
            self._rebuild_bubble_text_from_redakt_links(bubble_id)

        if affected_bubbles:
            self.bubbles_changed.emit(self._repository.get_all())
        if deleted:
            self.redakt_lines_changed.emit()
        return deleted

    def merge_redakt_lines(self, indices: List[int]) -> bool:
        """Объединить несколько выбранных строк в одну через переносы строки."""
        unique_indices = sorted({int(i) for i in indices if 0 <= int(i) < len(self._redakt_manager.lines)})
        if len(unique_indices) < 2:
            return False

        merged_text = "\n".join(
            str(self._redakt_manager.lines[index].get("text") or "")
            for index in unique_indices
        )
        first_index = unique_indices[0]
        affected_bubbles = {
            self._redakt_manager.lines[index].get("matched_bubble_id")
            for index in unique_indices
            if self._redakt_manager.lines[index].get("matched_bubble_id") is not None
        }

        first_line = self._redakt_manager.lines[first_index]
        first_line["text"] = merged_text
        first_line["used"] = False
        first_line["matched_bubble_id"] = None
        first_line["passed"] = False

        for index in reversed(unique_indices[1:]):
            self._redakt_manager.remove_line(index)

        for bubble_id in affected_bubbles:
            self._rebuild_bubble_text_from_redakt_links(bubble_id)

        if affected_bubbles:
            self.bubbles_changed.emit(self._repository.get_all())
        self.redakt_lines_changed.emit()
        return True

    def handle_redakt_backspace(self, indices: List[int]) -> tuple[int, int]:
        """Backspace по строкам редакта: удалить связь, если она есть, иначе удалить строку."""
        unique_indices = sorted({int(i) for i in indices if 0 <= int(i) < len(self._redakt_manager.lines)}, reverse=True)
        if not unique_indices:
            return 0, 0

        links_removed = 0
        lines_deleted = 0
        affected_bubbles = set()

        for index in unique_indices:
            if index >= len(self._redakt_manager.lines):
                continue
            line = self._redakt_manager.lines[index]
            bubble_id = line.get("matched_bubble_id")
            if bubble_id is not None:
                line["used"] = False
                line["passed"] = False
                line["matched_bubble_id"] = None
                affected_bubbles.add(bubble_id)
                links_removed += 1
            else:
                self._redakt_manager.remove_line(index)
                lines_deleted += 1

        for bubble_id in affected_bubbles:
            self._rebuild_bubble_text_from_redakt_links(bubble_id)

        if affected_bubbles:
            self.bubbles_changed.emit(self._repository.get_all())
        self.redakt_lines_changed.emit()
        return links_removed, lines_deleted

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

    def save_current_session(self, autosave: bool = False) -> None:
        """Persist current PSD folder work as a sidecar session."""
        if not self._folder_session_store or not self._psd_folder_service:
            return
        try:
            tile_manifest = getattr(self._psd_folder_service, "tile_manifest_path", "") or ""
            canvas_size = (0, 0)
            if self._psd_folder_service.tile_manager is not None:
                canvas_size = (
                    self._psd_folder_service.tile_manager.width,
                    self._psd_folder_service.tile_manager.height,
                )
            viewport_state = {}
            if self._viewport_state_provider is not None:
                try:
                    viewport_state = self._viewport_state_provider() or {}
                except Exception:
                    viewport_state = {}
            self._folder_session_store.save(
                bubbles=self._repository.get_all(),
                redakt_lines=getattr(self._redakt_manager, "lines", []),
                canvas_size=canvas_size,
                tile_manifest=tile_manifest,
                viewport_state=viewport_state,
                preset_name=str(self._settings.value("preset_style", "") or ""),
                processed_flags={
                    "clean_bugs_executed": self._clean_bugs_executed,
                    "style_detection_executed": self._style_detection_executed,
                },
                autosave=autosave,
            )
        except Exception as e:
            print(f"[ViewModel] Session save failed: {e}")

    def _schedule_session_autosave(self) -> None:
        if self._folder_session_store is not None:
            self._session_autosave_timer.start()

    def _restore_folder_session_if_valid(self) -> int:
        if not self._folder_session_store:
            return 0
        self._restored_viewport_state = {}
        session = self._folder_session_store.load(prefer_autosave=True)
        if not session:
            return 0
        sources_valid = self._folder_session_store.is_valid_for_sources(session)
        if not sources_valid:
            canvas_size = (0, 0)
            if self._psd_folder_service and self._psd_folder_service.tile_manager is not None:
                canvas_size = (
                    self._psd_folder_service.tile_manager.width,
                    self._psd_folder_service.tile_manager.height,
                )
            if not self._folder_session_store.can_restore_with_changed_sources(session, canvas_size):
                return 0
            self.status_message.emit("Autosave restored despite changed PSD timestamps; canvas size matches.")
        try:
            self._repository.clear()
            restored = 0
            for item in session.get("bubbles", []):
                bubble = BubbleData.from_dict(item)
                self._repository.add(bubble)
                restored += 1
            if isinstance(session.get("redakt_lines"), list):
                self._redakt_manager.lines = session["redakt_lines"]
            self._restored_viewport_state = dict(session.get("viewport_state") or {})
            return restored
        except Exception as e:
            print(f"[ViewModel] Session restore failed: {e}")
            self._repository.clear()
            self._restored_viewport_state = {}
            return 0

    def get_restored_viewport_state(self) -> dict:
        return dict(self._restored_viewport_state or {})

    def close_current_session(self, autosave: bool = True) -> None:
        """Close the current PSD folder session and reset owned state."""
        if autosave:
            self.save_current_session(autosave=True)
        self._session_autosave_timer.stop()
        self._cancel_all_workers()
        self._repository.clear()
        self._redakt_manager.clear()
        if self._psd_folder_service:
            self._psd_folder_service.cleanup()
        self._psd_folder_service = None
        self._export_psd_folder_service = None
        self._folder_session_store = None
        self._psd_combined_image_path = None
        self._psd_folder_output_dir = None
        self._current_image_path = None
        self._clean_bugs_executed = False
        self._style_detection_executed = False
        self._restored_viewport_state = {}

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
                if hasattr(worker, 'cancel'):
                    worker.cancel()
                worker.quit()
                worker.wait()
                self._active_workers[worker_name] = None

    def _on_match_done_batch(self, matches: list):
        """Обработчик пакета сопоставлений (Vector Match). Thread-safe."""
        debug_log("MainViewModel", f"SIGNAL RECEIVED: match_done_batch count={len(matches)}")
        
        for bubble_id, text, redakt_index in matches:
            self._update_bubble_safe(bubble_id, text)
            if 0 <= redakt_index < len(self._redakt_manager.lines):
                self._redakt_manager.lines[redakt_index]["used"] = True
                self._redakt_manager.lines[redakt_index]["matched_bubble_id"] = bubble_id
        
        self.redakt_lines_changed.emit()
        
        # Debounce UI update
        self._emit_bubbles_changed_debounced()

    def _emit_bubbles_changed_debounced(self):
        """Пулльсирующее обновление UI (Main Thread)."""
        if not self._bubbles_update_timer.isActive():
            self._bubbles_update_timer.start()

    def _on_bubbles_update_timeout(self):
        """Выполняется в Main Thread по таймеру."""
        debug_log("MainViewModel", "Update Pulsed: emitting bubbles_changed")
        self.bubbles_changed.emit(self._repository.get_all())


    def _update_bubble_safe(self, bubble_id: int, text: str):
        """Вспомогательный метод для безопасного обновления бабла в репозитории."""
        bubble = self._repository.get_by_id(bubble_id)
        if bubble is None:
            return
            
        # Сохранить оригинальный текст, если его еще нет (для отката)
        if bubble.original_text is None:
            bubble.original_text = bubble.text_content
            
        bubble.text_content = text
        bubble.text_validated = True
        self._repository.update(bubble)

    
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

    def prepare_bubbles_for_forming(self, bubbles: list) -> None:
        """
        Prepare bubbles for 'Form Text':
        1. If linked to Redakt -> Use Redakt text (ensure raw text from redakt line, not layered formed text).
        2. If NOT linked -> Revert to original_text (OCR/Manual) to avoid layering forms (e.g. double newlines).
        """
        for bubble in bubbles:
            data = getattr(bubble, "bubble_data", bubble)
            
            # Check if linked to any redakt line
            matched_line = None
            if self._redakt_manager and self._redakt_manager.lines:
                for line in self._redakt_manager.lines:
                    # Ensure we only match lines that are ACTIVE (not passed)
                    if not line.get("passed") and line.get("matched_bubble_id") == data.id:
                        matched_line = line
                        break
            
            if matched_line:
                # Case 1: Linked to Redakt
                # Reset to raw Redakt text
                raw_redakt_text = (matched_line.get("text") or "").strip()
                data.text_content = raw_redakt_text
                # Ensure original_text is preserved (it should be the OCR text)
                if data.original_text is None:
                     # Fallback: if missing, maybe we can't recover OCR, but we should set it to *something*
                     # unique so we don't think it's null. But conceptually original_text is Pre-Redakt.
                     pass
            else:
                # Case 2: Not linked (Manual or OCR)
                # We want to avoid layering "Form Text" on already formed text.
                if data.original_text is not None:
                    data.text_content = data.original_text
                else:
                    # First run of Form Text on raw OCR?
                    # Save current as original before forming
                    data.original_text = data.text_content
