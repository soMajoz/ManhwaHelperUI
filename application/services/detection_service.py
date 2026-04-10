# -*- coding: utf-8 -*-
"""
Detection Service (Application Layer)
Координирует процесс детекции: YOLO -> Conflict Resolution -> Repository
Принцип: Single Responsibility - координация бизнес-логики детекции
"""

from typing import List
from core.interfaces import IDetector, IBubbleRepository
from utils.types_struct import BubbleData
from utils.conflict_resolver import ConflictResolver


class DetectionService:
    """
    Сервис для обнаружения и обработки text bubbles.
    Инкапсулирует бизнес-логику детекции.
    """
    
    def __init__(
        self,
        detector: IDetector,
        repository: IBubbleRepository,
        conflict_resolver: ConflictResolver = None
    ):
        """
        Args:
            detector: Детектор объектов (YOLO)
            repository: Репозиторий для хранения bubbles
            conflict_resolver: Резолвер конфликтов (опционально)
        """
        self._detector = detector
        self._repository = repository
        self._conflict_resolver = conflict_resolver or ConflictResolver()
    
    def detect_and_store(self, image_path: str) -> List[BubbleData]:
        """
        Полный цикл детекции: обнаружение -> разрешение конфликтов -> сохранение
        
        Args:
            image_path: Путь к изображению
            
        Returns:
            Список обработанных и сохраненных bubbles
        """
        # 1. Детекция
        print(f"[DetectionService] Starting detection for: {image_path}")
        raw_bubbles = self._detector.detect(image_path)
        print(f"[DetectionService] Raw detections: {len(raw_bubbles)}")
        
        # 2. Разрешение конфликтов (вложенные bubbles)
        print(f"[DetectionService] Resolving conflicts...")
        # TODO: Conflict resolver нуждается в parent_widget для UI диалога
        # Пока пропускаем это и передаем напрямую
        resolved_bubbles = raw_bubbles  # self._conflict_resolver.resolve(raw_bubbles, image_path, None)
        print(f"[DetectionService] After conflict resolution: {len(resolved_bubbles)}")
        
        # 3. Сохранение в репозиторий
        self._repository.clear()  # Очищаем предыдущие данные
        added_count = self._repository.add_batch(resolved_bubbles)
        print(f"[DetectionService] Stored in repository: {added_count}")
        
        return resolved_bubbles
    
    def get_all_detections(self) -> List[BubbleData]:
        """Получить все сохраненные детекции"""
        return self._repository.get_all()
    
    def get_detection_count(self) -> int:
        """Получить количество детекций"""
        return self._repository.count()
    
    def clear_detections(self) -> None:
        """Очистить все детекции"""
        self._repository.clear()

    def set_filter_logos(self, enabled: bool) -> None:
        """Включить/выключить фильтрацию логотипов"""
        if hasattr(self._detector, 'set_filter_logos'):
            self._detector.set_filter_logos(enabled)
        else:
             print("[DetectionService] Warning: detector does not support set_filter_logos")
