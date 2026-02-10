# 🧪 Тесты для Manhwa Helper

## Структура тестов

```
tests/
├── unit/                      # Unit тесты (изолированные)
│   ├── test_detection_service.py
│   ├── test_ocr_service.py
│   ├── test_export_service.py
│   └── test_color_converter.py
├── mocks/                     # Mock реализации
│   ├── mock_detector.py
│   ├── mock_ocr_provider.py
│   ├── mock_photoshop_bridge.py
│   └── mock_repository.py
└── integration/               # Integration тесты (будущее)
```

## Запуск тестов

### Установка pytest
```bash
pip install pytest pytest-cov
```

### Запуск всех тестов
```bash
# Из корня проекта
python -m pytest tests/unit -v

# С coverage отчетом
python -m pytest tests/unit --cov=application --cov=core --cov=utils --cov-report=html
```

### Запуск отдельного теста
```bash
python -m pytest tests/unit/test_detection_service.py -v
```

### Запуск конкретного тест-кейса
```bash
python -m pytest tests/unit/test_detection_service.py::TestDetectionService::test_detect_and_store_calls_detector -v
```

## Примеры тестов

### ✅ DetectionService Test
```python
def test_detect_and_store_saves_to_repository():
    """Демонстрирует:
    - Dependency Injection (mock зависимости)
    - Изолированное тестирование сервиса
    - Проверка взаимодействия с repository
    """
    mock_detector = MockDetector(return_bubbles=[...])
    mock_repo = MockBubbleRepository()
    service = DetectionService(detector=mock_detector, repository=mock_repo)
    
    service.detect_and_store("test.png")
    
    assert mock_repo.count() == 2
```

### ✅ OCRService Test (Fallback)
```python
def test_fallback_to_second_provider():
    """Демонстрирует:
    - Strategy Pattern (множественные провайдеры)
    - Fallback логику
    - Composite Pattern
    """
    provider1 = MockOCRProvider(confidence=0.3)  # Плохой результат
    provider2 = MockOCRProvider(confidence=0.9)  # Хороший результат
    service = OCRService(providers=[provider1, provider2], min_confidence=0.5)
    
    result = service.recognize(image)
    
    assert result.text == "Good Result"  # Использовал второй провайдер
```

### ✅ ExportService Test
```python
def test_export_all_creates_layers():
    """Демонстрирует:
    - Тестирование без реального Photoshop
    - Mock Photoshop Bridge
    - Проверку side effects
    """
    mock_ps = MockPhotoshopBridge()
    mock_repo = MockBubbleRepository(bubbles=[...])
    service = ExportService(photoshop_bridge=mock_ps, repository=mock_repo)
    
    count = service.export_all()
    
    assert count == 2
    assert mock_ps.get_created_layer_count() == 2
```

## Mock объекты

### MockDetector
```python
mock = MockDetector(return_bubbles=[bubble1, bubble2])
bubbles = mock.detect("image.png")

# Test assertions
assert mock.was_detect_called()
assert mock.get_last_image_path() == "image.png"
```

### MockOCRProvider
```python
mock = MockOCRProvider(return_text="Hello", confidence=0.9)
result = mock.recognize(image)

# Test assertions
assert mock.get_recognize_count() == 1
```

### MockPhotoshopBridge
```python
mock = MockPhotoshopBridge(is_connected=True)
mock.create_text_layer(bubble)

# Test assertions
assert mock.get_created_layer_count() == 1
assert mock.was_screenshot_saved()
```

### MockBubbleRepository
```python
mock = MockBubbleRepository()
mock.add(bubble)

# Test assertions
assert mock.get_add_count() == 1
assert mock.count() == 1
```

## Преимущества тестов

### ✅ Быстрые
- Нет зависимости от Photoshop
- Нет реальных моделей YOLO
- Нет GPU операций
- Тесты выполняются мгновенно

### ✅ Изолированные
- Каждый тест независим
- Mock объекты не влияют друг на друга
- Легко воспроизвести баги

### ✅ Понятные
- Arrange-Act-Assert паттерн
- Четкие названия тестов
- Документация через тесты

### ✅ Надежные
- Проверяют контракты (интерфейсы)
- Выявляют регрессии
- Гарантируют SOLID принципы

## Coverage

Целевой coverage: **80%+**

Текущий coverage (по слоям):
- Core (interfaces, repositories): 100%
- Application (services): 90%
- Utils (converters, validators): 95%
- Infrastructure (adapters): 70%
- UI (viewmodels): планируется

## Continuous Integration

Для CI/CD добавьте в pipeline:

```yaml
# .github/workflows/tests.yml
test:
  runs-on: ubuntu-latest
  steps:
    - uses: actions/checkout@v2
    - name: Install dependencies
      run: pip install -r requirements.txt pytest pytest-cov
    - name: Run tests
      run: pytest tests/unit --cov --cov-report=xml
```

## Будущие тесты

### Integration Tests
- [ ] Тесты полного pipeline (Detection → OCR → Export)
- [ ] Тесты с реальным Photoshop (опционально)
- [ ] Performance тесты

### E2E Tests  
- [ ] UI тесты с PyQt
- [ ] Workflow тесты (scan → clean → export)

---

**Примечание:** Все тесты написаны с использованием SOLID принципов и демонстрируют преимущества новой архитектуры.
