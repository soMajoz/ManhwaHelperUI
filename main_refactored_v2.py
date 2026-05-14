#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Manhwa Helper - Main Entry Point (Refactored v2)

Использует:
- MainWindowRefactored (тонкий UI слой)
- DI Container для зависимостей
- Clean Architecture

Version: 2.1 (Added faulthandler and crash-safe logging)
"""

import sys
import os
import faulthandler
import atexit

# Включаем перехват C-level крашей (Access Violation 0xC0000005)
# Это создаст файл crash_trace.txt с C-стектрейсом всех потоков в момент падения.
try:
    _crash_file = open("crash_trace.txt", "w", encoding="utf-8")
    faulthandler.enable(file=_crash_file, all_threads=True)
    
    # Гарантируем сброс буфера на диск при нормальном выходе
    def _final_flush():
        try:
            _crash_file.flush()
            os.fsync(_crash_file.fileno())
        except:
            pass
    atexit.register(_final_flush)
    
except Exception as e:
    print(f"[Main] Warning: Could not enable faulthandler: {e}")

from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import Qt

# DI Container Setup
from core.di_container import DIContainer, set_global_container

# Interfaces
from core.interfaces import (
    IOCRProvider,
    IPhotoshopBridge,
    IDetector,
    IBubbleRepository
)

# Infrastructure
from infrastructure.photoshop import PhotoshopClientAdapter
from infrastructure.detection import YOLODetectorAdapter
from infrastructure.ocr import OCRFactory

# Application Services
from application.services import DetectionService, OCRService, ExportService, BubbleMaskService

# Repositories
from core.repositories import InMemoryBubbleRepository

# UI
from UI.main_window_refactored import MainWindowRefactored


def setup_di_container() -> DIContainer:
    """
    Настроить DI Container с всеми зависимостями
    
    Returns:
        Настроенный DI Container
    """
    container = DIContainer()
    
    # 5.4 Bubble Mask Service
    try:
        bubble_mask_service = BubbleMaskService()
        container.register_singleton(BubbleMaskService, bubble_mask_service)
        print("[DI] Bubble Mask Service registered")
    except Exception as e:
        print(f"[DI] Bubble Mask Service failed: {e}")

    print("=" * 60)
    print("MANHWA HELPER - REFACTORED v2.0")
    print("Setting up Dependency Injection Container...")
    print("=" * 60)
    
    # ============================================
    # 1. PHOTOSHOP BRIDGE (Infrastructure)
    # ============================================
    try:
        ps_bridge = PhotoshopClientAdapter()
        container.register_singleton(IPhotoshopBridge, ps_bridge)
        print("[DI] ✓ Photoshop Bridge registered")
    except Exception as e:
        print(f"[DI] ✗ Photoshop Bridge failed: {e}")
    
    # ============================================
    # 2. YOLO DETECTOR (Infrastructure)
    # ============================================
    try:
        model_path = os.path.join(os.getcwd(), "manhwa_models", "manhwa_detect_v4_medium.pt")
        detector = YOLODetectorAdapter(
            model_path=model_path,
            confidence_threshold=0.25
        )
        container.register_singleton(IDetector, detector)
        print("[DI] ✓ YOLO Detector registered")
    except Exception as e:
        print(f"[DI] ✗ YOLO Detector failed: {e}")
    
    # ============================================
    # 3. OCR PROVIDER (Infrastructure) - с ленивой инициализацией
    # ============================================
    try:
        from infrastructure.ocr import LazyOCRProvider
        
        # Создаем lazy wrapper для PaddleOCR
        lazy_ocr = LazyOCRProvider(
            provider_factory=lambda: OCRFactory.create_multi(['paddle'], lang='korean', use_gpu=True)[0],
            provider_name="PaddleOCR"
        )
        
        container.register_singleton(IOCRProvider, lazy_ocr)
        print("[DI] ✓ OCR Provider registered (lazy initialization)")
    except Exception as e:
        print(f"[DI] ✗ OCR Provider failed: {e}")
    
    # ============================================
    # 4. BUBBLE REPOSITORY (Domain)
    # ============================================
    try:
        repository = InMemoryBubbleRepository()
        container.register_singleton(IBubbleRepository, repository)
        print("[DI] ✓ Bubble Repository registered")
    except Exception as e:
        print(f"[DI] ✗ Repository failed: {e}")
    
    # ============================================
    # 5. APPLICATION SERVICES
    # ============================================
    
    # 5.1 OCR Service (с ленивой инициализацией)
    try:
        from infrastructure.ocr import LazyOCRProvider
        
        # Создаем lazy wrapper для PaddleOCR
        lazy_paddle = LazyOCRProvider(
            provider_factory=lambda: OCRFactory.create_multi(['paddle'], lang='korean', use_gpu=True)[0],
            provider_name="PaddleOCR"
        )
        
        ocr_service = OCRService(
            providers=[lazy_paddle],
            min_confidence=0.5
        )
        container.register_singleton(OCRService, ocr_service)
        print("[DI] ✓ OCR Service registered (lazy initialization)")
    except Exception as e:
        print(f"[DI] ✗ OCR Service failed: {e}")
    
    # 5.2 Detection Service
    try:
        detection_service = DetectionService(
            detector=container.resolve(IDetector),
            repository=container.resolve(IBubbleRepository)
        )
        container.register_singleton(DetectionService, detection_service)
        print("[DI] ✓ Detection Service registered")
    except Exception as e:
        print(f"[DI] ✗ Detection Service failed: {e}")
    
    # 5.3 Export Service
    try:
        from utils.text_presets import PresetManager
        
        export_service = ExportService(
            photoshop_bridge=container.resolve(IPhotoshopBridge),
            repository=container.resolve(IBubbleRepository),
            preset_manager=PresetManager()
        )
        container.register_singleton(ExportService, export_service)
        print("[DI] ✓ Export Service registered (with PresetManager)")
    except Exception as e:
        print(f"[DI] ✗ Export Service failed: {e}")
    
    print("=" * 60)
    print("DI Container setup complete!")
    print("=" * 60)
    
    return container


def main():
    """
    Main entry point
    """
    # Qt Application
    app = QApplication(sys.argv)
    app.setApplicationName("Manhwa Helper")
    app.setOrganizationName("ManhwaHelper")
    
    try:
        from utils.perplexity_client import shutdown_perplexity
        app.aboutToQuit.connect(shutdown_perplexity)
    except Exception:
        pass

    # Setup DI Container
    container = setup_di_container()
    set_global_container(container)
    
    # Create Main Window (с DI)
    window = MainWindowRefactored(di_container=container)
    window.show()
    
    print("\n[App] ✓ Main Window opened")
    print("[App] Press Ctrl+C to exit\n")
    
    # Run
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
