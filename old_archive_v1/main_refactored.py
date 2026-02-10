# -*- coding: utf-8 -*-
"""
ARCHIVE: Промежуточная точка входа (main_refactored с legacy MainWindow).
Актуальный стартер: main_refactored_v2.py в корне проекта.
"""
import sys
import os
from PyQt6.QtWidgets import QApplication
import multiprocessing

# Путь к проекту и архиву
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _root)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# === NEW ARCHITECTURE IMPORTS ===
from core.di_container import DIContainer
from core.interfaces import (
    IDetector, 
    IPhotoshopBridge, 
    IOCRProvider, 
    IBubbleRepository
)
from core.repositories import InMemoryBubbleRepository
from application.services import DetectionService, OCRService, ExportService

# === INFRASTRUCTURE ADAPTERS ===
from infrastructure.detection import YOLODetectorAdapter
from infrastructure.photoshop import PhotoshopClientAdapter
from infrastructure.ocr import OCRFactory  # Используем Factory вместо прямого импорта

# === UI (legacy MainWindow из архива) ===
from UI_legacy.main_window import MainWindow


def setup_di_container() -> DIContainer:
    """
    Настройка Dependency Injection Container
    Регистрируем все зависимости приложения
    """
    container = DIContainer()
    
    print("[DI Setup] Initializing Dependency Injection Container...")
    
    # ===================================
    # INFRASTRUCTURE LAYER
    # ===================================
    
    # 1. Photoshop Bridge
    try:
        ps_bridge = PhotoshopClientAdapter()
        container.register_singleton(IPhotoshopBridge, ps_bridge)
        print("[DI Setup] ✓ Photoshop Bridge registered")
    except Exception as e:
        print(f"[DI Setup] ⚠ Photoshop Bridge failed: {e}")
        container.register_singleton(IPhotoshopBridge, None)
    
    # 2. OCR Provider (через Factory)
    try:
        # Используем OCRFactory для создания провайдера
        ocr_provider = OCRFactory.create('paddle', lang='korean', use_gpu=True)
        container.register_singleton(IOCRProvider, ocr_provider)
        print("[DI Setup] ✓ OCR Provider registered (Paddle, Korean) [via Factory]")
    except Exception as e:
        print(f"[DI Setup] ⚠ OCR Provider failed: {e}")
        container.register_singleton(IOCRProvider, None)
    
    # 3. YOLO Detector
    try:
        model_path = os.path.join(os.getcwd(), "manhwa_models", "manhwa_detect_v4_medium.pt")
        if os.path.exists(model_path):
            detector = YOLODetectorAdapter(model_path, confidence_threshold=0.25)
            container.register_singleton(IDetector, detector)
            print(f"[DI Setup] ✓ Detector registered (YOLO v4)")
        else:
            print(f"[DI Setup] ⚠ Model not found: {model_path}")
            container.register_singleton(IDetector, None)
    except Exception as e:
        print(f"[DI Setup] ⚠ Detector failed: {e}")
        container.register_singleton(IDetector, None)
    
    # ===================================
    # DOMAIN LAYER
    # ===================================
    
    # 4. Repository
    repository = InMemoryBubbleRepository()
    container.register_singleton(IBubbleRepository, repository)
    print("[DI Setup] ✓ Repository registered (InMemory)")
    
    # ===================================
    # APPLICATION LAYER
    # ===================================
    
    # 5. Detection Service
    if container.try_resolve(IDetector) and container.try_resolve(IBubbleRepository):
        detection_service = DetectionService(
            detector=container.resolve(IDetector),
            repository=container.resolve(IBubbleRepository)
        )
        container.register_singleton(DetectionService, detection_service)
        print("[DI Setup] ✓ Detection Service registered")
    
    # 6. OCR Service (с поддержкой множественных провайдеров)
    try:
        # Создаем несколько провайдеров для fallback
        # В будущем можно добавить ['paddle', 'easy', 'manga']
        providers = OCRFactory.create_multi(['paddle'], lang='korean', use_gpu=True)
        
        ocr_service = OCRService(
            providers=providers,
            min_confidence=0.5
        )
        container.register_singleton(OCRService, ocr_service)
        print(f"[DI Setup] ✓ OCR Service registered (with {len(providers)} providers)")
    except Exception as e:
        print(f"[DI Setup] ⚠ OCR Service failed: {e}")
    
    # 7. Export Service
    if container.try_resolve(IPhotoshopBridge) and container.try_resolve(IBubbleRepository):
        export_service = ExportService(
            photoshop_bridge=container.resolve(IPhotoshopBridge),
            repository=container.resolve(IBubbleRepository)
        )
        container.register_singleton(ExportService, export_service)
        print("[DI Setup] ✓ Export Service registered")
    
    print(f"[DI Setup] Container statistics: {container.get_statistics()}")
    return container


def main():
    """
    Точка входа приложения с новой архитектурой
    """
    multiprocessing.freeze_support()
    
    # Лекарство от protobuf
    os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
    
    # Создаем Qt приложение
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    
    # Настраиваем DI Container
    container = setup_di_container()
    
    # ВРЕМЕННО: используем старый MainWindow
    # TODO: Создать новый MainWindow с DI инъекцией
    print("\n[Main] Creating MainWindow (legacy version)...")
    print("[Main] ⚠ Note: Using legacy MainWindow. New refactored version in progress.")
    window = MainWindow()
    
    # БУДУЩЕЕ: Новый MainWindow с DI
    # viewmodel = MainViewModel(
    #     detection_service=container.resolve(DetectionService),
    #     ocr_service=container.resolve(OCRService),
    #     export_service=container.resolve(ExportService)
    # )
    # window = MainWindow(viewmodel)
    
    window.show()
    
    print("\n[Main] Application started successfully!")
    print("[Main] Refactored architecture is active (DI Container ready)")
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
