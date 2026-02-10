---
name: SOLID DRY Refactoring Plan
overview: Глубокий рефакторинг архитектуры проекта Manhwa Helper с применением SOLID принципов, устранением дублирования кода (DRY) и внедрением слоёной архитектуры. Проект сейчас страдает от God Objects, tight coupling и смешивания ответственностей.
todos:
  - id: phase1-interfaces
    content: Создать core/interfaces/ с Protocol классами для всех ключевых компонентов
    status: completed
  - id: phase1-repos
    content: Создать Repository паттерн для управления BubbleData
    status: completed
  - id: phase2-ui-components
    content: Извлечь UI компоненты из MainWindow в отдельные виджеты
    status: completed
  - id: phase2-viewmodel
    content: Создать MainViewModel для управления состоянием
    status: completed
  - id: phase2-app-services
    content: Создать Application Services (DetectionService, OCRService, ExportService)
    status: completed
  - id: phase2-refactor-mainwindow
    content: Переписать MainWindow как тонкий UI слой с DI
    status: completed
  - id: phase3-split-psbridge
    content: Разделить ps_bridge на PhotoshopClient, JSXGenerator, DPIConverter
    status: completed
  - id: phase3-jsx-strategies
    content: Создать Strategy паттерн для генерации JSX блоков
    status: completed
  - id: phase4-ocr-adapters
    content: Создать Adapter паттерн для всех OCR провайдеров
    status: completed
  - id: phase4-ocr-factory
    content: Создать OCRFactory и OCRService с fallback логикой
    status: completed
  - id: phase5-di-container
    content: Создать DI Container и обновить main.py
    status: completed
  - id: phase6-common-utils
    content: Создать общие утилиты (ColorConverter, validators) для устранения дублирования
    status: completed
  - id: phase6-base-dialogs
    content: Создать BaseDialog для устранения дублирования в диалогах
    status: completed
  - id: phase6-commands
    content: Реализовать Command Pattern для операций с бабблами
    status: completed
  - id: phase7-mocks
    content: Создать Mock/Stub реализации для всех интерфейсов
    status: completed
  - id: phase7-tests
    content: Написать unit тесты для каждого слоя архитектуры
    status: completed
---

# План рефакторинга Manhwa Helper: SOLID + DRY

## Текущие проблемы архитектуры

### 1. Нарушения SOLID

#### Single Responsibility Principle (SRP)

- [`UI/main_window.py`](UI/main_window.py) (888 строк) - God Class, выполняет:
  - Управление UI (setup toolbars, buttons, layouts)
  - Координацию бизнес-логики (scan, clean, export)
  - Управление состоянием (page navigation, flags)
  - Прямое взаимодействие с 11+ зависимостями

- [`utils/ps_bridge.py`](utils/ps_bridge.py) (531 строка) - множественная ответственность:
  - Связь с Photoshop COM
  - Генерация JSX скриптов
  - Форматирование данных
  - DPI конвертация

- [`utils/ocr.py`](utils/ocr.py) (197 строк):
  - Инициализация моделей
  - Обработка изображений
  - Валидация текста
  - Управление GPU

#### Open/Closed Principle (OCP)

- Невозможно добавить новый тип OCR без модификации существующего класса
- Жестко закодированные типы детекций (CLASS_NAMES)
- Нет возможности расширить типы экспорта

#### Liskov Substitution Principle (LSP)

- Отсутствие абстракций/интерфейсов
- Невозможность подменить реализации (mock для тестов)

#### Interface Segregation Principle (ISP)

- Клиенты зависят от методов, которые не используют
- PhotoshopClient содержит методы для разных целей

#### Dependency Inversion Principle (DIP)

- MainWindow зависит от конкретных реализаций вместо абстракций
- Прямые импорты всех утилит (tight coupling)
- Workers создают свои зависимости вместо инъекции

### 2. Нарушения DRY

- **Дублирование OCR классов**: `ocr.py`, `ocr_easy.py`, `ocr_manga.py` - похожая логика
- **Повторяющаяся валидация**: в `TextCorrectionDialog`, `NestedValidationDialog`
- **Дублирование логики сохранения**: в `dataset_utils.py` и `export_logic.py`
- **Повторяющиеся color conversions**: в `ps_bridge.py`, `style_detection.py`

### 3. Отсутствие слоёв

```mermaid
graph TD
    MainWindow[MainWindow 888 LOC] --> ALL[Все модули напрямую]
    ALL --> PS[PhotoshopClient]
    ALL --> OCR[OCRHandler]
    ALL --> Detector[BubbleDetector]
    ALL --> StyleDet[StyleDetector]
    ALL --> Redakt[RedaktManager]
    ALL --> Conflict[ConflictResolver]
    ALL --> Export[export_logic]
    ALL --> Dataset[DatasetSaver]
    
    style MainWindow fill:#f96,stroke:#333,stroke-width:3px
    style ALL fill:#f66,stroke:#333,stroke-width:2px
```

## Целевая архитектура (Clean Architecture + MVVM)

```mermaid
graph TB
    subgraph Presentation[Presentation Layer]
        MainView[MainView UI Only]
        Dialogs[Dialogs Components]
        Canvas[Canvas Component]
        ViewModel[ViewModels State]
    end
    
    subgraph Application[Application Layer]
        Commands[Command Handlers]
        Queries[Query Handlers]
        Services[Application Services]
    end
    
    subgraph Domain[Domain Layer]
        Entities[Entities BubbleData]
        Repositories[Repository Interfaces]
        DomainServices[Domain Services]
    end
    
    subgraph Infrastructure[Infrastructure Layer]
        PSAdapter[Photoshop Adapter]
        OCRAdapter[OCR Adapter]
        YOLOAdapter[YOLO Detector Adapter]
        FileStorage[File Storage]
    end
    
    MainView --> ViewModel
    ViewModel --> Commands
    ViewModel --> Queries
    Commands --> Services
    Services --> DomainServices
    Services --> Repositories
    DomainServices --> Entities
    Repositories --> PSAdapter
    Repositories --> OCRAdapter
    Repositories --> YOLOAdapter
    
    style Presentation fill:#e1f5fe
    style Application fill:#fff9c4
    style Domain fill:#f3e5f5
    style Infrastructure fill:#c8e6c9
```

## Фаза 1: Создание абстракций (DIP + ISP)

### 1.1 Определить интерфейсы (Protocols)

Создать [`core/interfaces/`](core/interfaces/):

```python
# core/interfaces/ocr_interface.py
from typing import Protocol
from dataclasses import dataclass

@dataclass
class OCRResult:
    text: str
    confidence: float
    language: str

class IOCRProvider(Protocol):
    def recognize(self, image: np.ndarray) -> OCRResult: ...
    def set_language(self, lang: str) -> None: ...
    def cleanup(self) -> None: ...
```
```python
# core/interfaces/photoshop_interface.py
class IPhotoshopBridge(Protocol):
    def connect(self) -> bool: ...
    def save_screenshot(self, path: str) -> str: ...
    def create_text_layer(self, bubble: BubbleData) -> None: ...
    def get_active_document_name(self) -> Optional[str]: ...
```
```python
# core/interfaces/detector_interface.py
class IDetector(Protocol):
    def detect(self, image_path: str) -> List[BubbleData]: ...
```

### 1.2 Создать Repository паттерн

```python
# core/repositories/bubble_repository.py
class IBubbleRepository(Protocol):
    def get_all(self) -> List[BubbleData]: ...
    def add(self, bubble: BubbleData) -> None: ...
    def remove(self, bubble_id: int) -> None: ...
    def update(self, bubble: BubbleData) -> None: ...
```

## Фаза 2: Разбить MainWindow (SRP)

### 2.1 Извлечь UI компоненты

Создать [`UI/components/`](UI/components/):

- `toolbar_widget.py` - левая панель инструментов
- `top_controls_widget.py` - верхняя панель управления
- `status_bar_widget.py` - статус бар с файлом

### 2.2 Создать ViewModel

```python
# UI/viewmodels/main_viewmodel.py
class MainViewModel:
    def __init__(
        self,
        detector_service: IDetectionService,
        ocr_service: IOCRService,
        export_service: IExportService,
        settings: QSettings
    ):
        self.detector_service = detector_service
        self.ocr_service = ocr_service
        self.export_service = export_service
        self.settings = settings
        
        # Observable state
        self.bubbles: List[BubbleData] = []
        self.current_page: int = 1
        self.is_loading: bool = False
        
    def scan_photoshop(self) -> None:
        # Business logic здесь
        pass
```

### 2.3 Создать Application Services

```python
# application/services/detection_service.py
class DetectionService:
    def __init__(
        self,
        detector: IDetector,
        conflict_resolver: ConflictResolver,
        repository: IBubbleRepository
    ):
        self._detector = detector
        self._conflict_resolver = conflict_resolver
        self._repository = repository
        
    async def scan_and_detect(self, image_path: str) -> List[BubbleData]:
        raw_bubbles = self._detector.detect(image_path)
        resolved = self._conflict_resolver.resolve(raw_bubbles)
        for bubble in resolved:
            self._repository.add(bubble)
        return resolved
```

### 2.4 Разделить MainWindow

Новый [`UI/main_window.py`](UI/main_window.py) (~150 строк):

```python
class MainWindow(QMainWindow):
    def __init__(self, viewmodel: MainViewModel):
        super().__init__()
        self.viewmodel = viewmodel
        self._setup_ui()
        self._bind_viewmodel()
        
    def _setup_ui(self):
        self.toolbar = ToolbarWidget()
        self.top_controls = TopControlsWidget()
        self.canvas = EditorCanvas()
        self.status_bar = StatusBarWidget()
        # Layout only
```

## Фаза 3: Рефакторинг ps_bridge.py (SRP + OCP)

### 3.1 Разделить на классы

```
infrastructure/photoshop/
├── photoshop_client.py (COM connection only)
├── jsx_generator.py (Script generation)
├── dpi_converter.py (DPI calculations)
└── text_layer_factory.py (Layer creation logic)
```
```python
# infrastructure/photoshop/jsx_generator.py
class JSXScriptGenerator:
    def generate_text_layer_script(
        self, 
        bubble: BubbleData,
        style: TextStyle
    ) -> str:
        blocks = [
            self._generate_base_block(bubble),
            self._generate_typography_block(style),
        ]
        if style.stroke_enabled:
            blocks.append(self._generate_stroke_block(style))
        # ...
        return "\n".join(blocks)
```

### 3.2 Strategy Pattern для JSX блоков

```python
# infrastructure/photoshop/jsx_strategies/
class IJSXBlockStrategy(Protocol):
    def generate(self, data: Any) -> str: ...

class StrokeBlockStrategy(IJSXBlockStrategy): ...
class GlowBlockStrategy(IJSXBlockStrategy): ...
class GradientBlockStrategy(IJSXBlockStrategy): ...
```

## Фаза 4: Унификация OCR (DRY)

### 4.1 Создать Adapter паттерн

```python
# infrastructure/ocr/
class PaddleOCRAdapter(IOCRProvider):
    def recognize(self, image: np.ndarray) -> OCRResult: ...

class EasyOCRAdapter(IOCRProvider):
    def recognize(self, image: np.ndarray) -> OCRResult: ...

class MangaOCRAdapter(IOCRProvider):
    def recognize(self, image: np.ndarray) -> OCRResult: ...
```

### 4.2 Factory Pattern

```python
# infrastructure/ocr/ocr_factory.py
class OCRFactory:
    @staticmethod
    def create(provider_type: str, lang: str, use_gpu: bool) -> IOCRProvider:
        if provider_type == "paddle":
            return PaddleOCRAdapter(lang, use_gpu)
        elif provider_type == "easy":
            return EasyOCRAdapter(lang, use_gpu)
        # ...
```

### 4.3 Composite Pattern для fallback

```python
# application/services/ocr_service.py
class OCRService:
    def __init__(self, providers: List[IOCRProvider]):
        self._providers = providers
        
    def recognize(self, image: np.ndarray) -> OCRResult:
        for provider in self._providers:
            try:
                result = provider.recognize(image)
                if result.confidence > 0.5:
                    return result
            except Exception:
                continue
        raise OCRException("All providers failed")
```

## Фаза 5: Dependency Injection

### 5.1 Создать DI Container

```python
# core/di_container.py
class DIContainer:
    def __init__(self):
        self._services = {}
        
    def register_singleton(self, interface: Type, implementation: Any):
        self._services[interface] = implementation
        
    def resolve(self, interface: Type) -> Any:
        return self._services[interface]
```

### 5.2 Обновить main.py

```python
# main.py
def main():
    container = DIContainer()
    
    # Infrastructure
    container.register_singleton(
        IPhotoshopBridge, 
        PhotoshopClient()
    )
    container.register_singleton(
        IOCRProvider,
        OCRFactory.create("paddle", "korean", use_gpu=True)
    )
    container.register_singleton(
        IDetector,
        YOLODetector(model_path="...")
    )
    
    # Repositories
    container.register_singleton(
        IBubbleRepository,
        InMemoryBubbleRepository()
    )
    
    # Services
    container.register_singleton(
        DetectionService,
        DetectionService(
            container.resolve(IDetector),
            ConflictResolver(),
            container.resolve(IBubbleRepository)
        )
    )
    
    # ViewModel
    viewmodel = MainViewModel(
        container.resolve(DetectionService),
        container.resolve(OCRService),
        container.resolve(ExportService),
        QSettings()
    )
    
    # UI
    window = MainWindow(viewmodel)
    window.show()
```

## Фаза 6: Устранение дублирования (DRY)

### 6.1 Общие утилиты

```python
# utils/color_converter.py (DRY - single place)
class ColorConverter:
    @staticmethod
    def hex_to_rgb(hex_str: str) -> Tuple[int, int, int]: ...
    
    @staticmethod
    def rgb_to_hex(r: int, g: int, b: int) -> str: ...
```

### 6.2 Базовые диалоги

```python
# UI/dialogs/base_dialog.py
class BaseValidationDialog(QDialog):
    # Общая логика для всех диалогов валидации
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_base_ui()
        
class BubbleValidationDialog(BaseValidationDialog):
    # Специфичная логика
    pass
```

### 6.3 Command Pattern для операций

```python
# application/commands/
class Command(Protocol):
    def execute(self) -> Any: ...
    def undo(self) -> None: ...

class DeleteBubbleCommand(Command): ...
class CreateBubbleCommand(Command): ...
class UpdateStyleCommand(Command): ...
```

## Фаза 7: Тестируемость

### 7.1 Создать Mock/Stub реализации

```python
# tests/mocks/
class MockPhotoshopBridge(IPhotoshopBridge):
    def connect(self) -> bool:
        return True
    
    def create_text_layer(self, bubble: BubbleData) -> None:
        self.created_layers.append(bubble)
```

### 7.2 Unit тесты для каждого слоя

```
tests/
├── unit/
│   ├── test_detection_service.py
│   ├── test_ocr_adapters.py
│   ├── test_jsx_generator.py
│   └── test_viewmodels.py
└── integration/
    └── test_full_pipeline.py
```

## Итоговая структура проекта

```
manhwa_helper/
├── core/                          # Domain Layer
│   ├── entities/
│   │   ├── bubble.py             # BubbleData entity
│   │   └── text_style.py         # TextStyle entity
│   ├── interfaces/               # Contracts (DIP)
│   │   ├── ocr_interface.py
│   │   ├── photoshop_interface.py
│   │   ├── detector_interface.py
│   │   └── repository_interface.py
│   ├── repositories/             # Repository abstractions
│   │   └── bubble_repository.py
│   └── services/                 # Domain services
│       └── conflict_resolver.py
│
├── application/                   # Application Layer
│   ├── services/                 # Use cases
│   │   ├── detection_service.py
│   │   ├── ocr_service.py
│   │   ├── export_service.py
│   │   └── style_analysis_service.py
│   ├── commands/                 # Command handlers
│   │   ├── scan_command.py
│   │   ├── clean_command.py
│   │   └── export_command.py
│   └── queries/
│       └── bubble_queries.py
│
├── infrastructure/                # Infrastructure Layer
│   ├── photoshop/
│   │   ├── photoshop_client.py   # COM adapter
│   │   ├── jsx_generator.py      # Script generation
│   │   ├── dpi_converter.py
│   │   └── strategies/
│   │       ├── stroke_strategy.py
│   │       └── gradient_strategy.py
│   ├── ocr/
│   │   ├── paddle_adapter.py
│   │   ├── easy_adapter.py
│   │   └── ocr_factory.py
│   ├── detection/
│   │   └── yolo_detector.py
│   └── persistence/
│       └── json_repository.py
│
├── UI/                            # Presentation Layer
│   ├── viewmodels/
│   │   ├── main_viewmodel.py
│   │   └── canvas_viewmodel.py
│   ├── components/               # UI widgets
│   │   ├── toolbar_widget.py
│   │   ├── top_controls_widget.py
│   │   └── status_bar_widget.py
│   ├── dialogs/
│   │   ├── base_dialog.py        # DRY
│   │   └── validation_dialogs.py
│   ├── canvas/
│   │   ├── view.py
│   │   └── items.py
│   └── main_window.py            # Thin orchestrator
│
├── utils/                         # Shared utilities
│   ├── color_converter.py        # DRY
│   ├── image_utils.py
│   └── validators.py
│
└── tests/
    ├── unit/
    ├── integration/
    └── mocks/
```

## Метрики улучшения

### До рефакторинга:

- MainWindow: 888 строк
- ps_bridge: 531 строка
- 11 прямых зависимостей в MainWindow
- 0 интерфейсов
- 0 unit тестов для core logic

### После рефакторинга:

- MainWindow: ~150 строк (UI only)
- Каждый класс: < 200 строк (SRP)
- Зависимости через интерфейсы (DIP)
- 15+ интерфейсов/протоколов
- 80%+ покрытие тестами

## Преимущества

1. **Testability**: Все компоненты тестируемы через mock интерфейсы
2. **Maintainability**: Легко найти и изменить конкретную функциональность
3. **Extensibility**: Добавление новых OCR/экспорт без изменения существующего кода (OCP)
4. **Separation of Concerns**: Четкое разделение UI, бизнес-логики и инфраструктуры
5. **Reusability**: Компоненты переиспользуемы в других проектах
6. **Type Safety**: Интерфейсы обеспечивают контракты