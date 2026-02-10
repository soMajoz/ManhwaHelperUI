# -*- coding: utf-8 -*-
"""
Dependency Injection Container
Центральное место для управления зависимостями приложения
Принцип: Dependency Inversion (DIP) - зависимость от абстракций через контейнер
"""

from typing import Type, Any, Dict, Callable, Optional


class DIContainer:
    """
    Простой DI контейнер для управления зависимостями.
    Поддерживает:
    - Singleton регистрацию
    - Factory регистрацию
    - Автоматическое разрешение зависимостей
    """
    
    def __init__(self):
        self._singletons: Dict[Type, Any] = {}
        self._factories: Dict[Type, Callable] = {}
        self._instances: Dict[Type, Any] = {}
    
    def register_singleton(self, interface: Type, implementation: Any) -> None:
        """
        Зарегистрировать singleton (один экземпляр на все приложение)
        
        Args:
            interface: Тип интерфейса (Protocol класс или абстрактный класс)
            implementation: Конкретная реализация
            
        Example:
            container.register_singleton(IDetector, YOLODetector(model_path))
        """
        self._singletons[interface] = implementation
        print(f"[DI] Registered singleton: {interface.__name__} -> {type(implementation).__name__}")
    
    def register_factory(self, interface: Type, factory: Callable) -> None:
        """
        Зарегистрировать factory (новый экземпляр при каждом вызове)
        
        Args:
            interface: Тип интерфейса
            factory: Функция для создания экземпляра
            
        Example:
            container.register_factory(IOCRProvider, lambda: PaddleOCRAdapter('korean'))
        """
        self._factories[interface] = factory
        print(f"[DI] Registered factory: {interface.__name__}")
    
    def resolve(self, interface: Type) -> Any:
        """
        Получить экземпляр по интерфейсу
        
        Args:
            interface: Тип для разрешения
            
        Returns:
            Экземпляр реализации
            
        Raises:
            KeyError: Если интерфейс не зарегистрирован
        """
        # 1. Проверяем singletons
        if interface in self._singletons:
            return self._singletons[interface]
        
        # 2. Проверяем уже созданные instances из factories
        if interface in self._instances:
            return self._instances[interface]
        
        # 3. Создаем из factory
        if interface in self._factories:
            instance = self._factories[interface]()
            self._instances[interface] = instance
            return instance
        
        raise KeyError(
            f"Interface {interface.__name__} not registered in DI Container. "
            f"Available: {list(self._singletons.keys()) + list(self._factories.keys())}"
        )
    
    def try_resolve(self, interface: Type) -> Optional[Any]:
        """
        Попытаться получить экземпляр (без exception если не найдено)
        
        Args:
            interface: Тип для разрешения
            
        Returns:
            Экземпляр или None если не зарегистрирован
        """
        try:
            return self.resolve(interface)
        except KeyError:
            return None
    
    def has(self, interface: Type) -> bool:
        """Проверить зарегистрирован ли интерфейс"""
        return (interface in self._singletons or 
                interface in self._factories or 
                interface in self._instances)
    
    def clear(self) -> None:
        """Очистить все регистрации (для тестов)"""
        self._singletons.clear()
        self._factories.clear()
        self._instances.clear()
    
    def get_statistics(self) -> Dict[str, int]:
        """Получить статистику контейнера"""
        return {
            'singletons': len(self._singletons),
            'factories': len(self._factories),
            'instances': len(self._instances),
        }


# Глобальный контейнер приложения
_app_container: Optional[DIContainer] = None


def get_container() -> DIContainer:
    """Получить глобальный DI контейнер"""
    global _app_container
    if _app_container is None:
        _app_container = DIContainer()
    return _app_container


def set_global_container(container: DIContainer) -> None:
    """Установить глобальный DI контейнер"""
    global _app_container
    _app_container = container


def reset_container() -> None:
    """Сбросить глобальный контейнер (для тестов)"""
    global _app_container
    _app_container = None
