# -*- coding: utf-8 -*-
"""
Photoshop Connection Manager
Отдельная ответственность: управление COM подключением
Принцип: Single Responsibility - только подключение и базовые операции
"""

import win32com.client as win32
from typing import Optional


class PhotoshopConnectionManager:
    """
    Управляет подключением к Photoshop через COM.
    Только connection management, никакой другой логики.
    """
    
    def __init__(self):
        self._app = None
        self._connected = False
    
    def connect(self) -> bool:
        """
        Подключиться к Photoshop через COM
        
        Returns:
            True если подключение успешно
        """
        try:
            self._app = win32.GetObject(None, "Photoshop.Application")
            self._connected = True
            print(f"[PS Connection] Connected to Photoshop {self._app.Version}")
            return True
        except Exception as e:
            print(f"[PS Connection] Failed to connect: {e}")
            self._connected = False
            return False
    
    def verify_connection(self) -> bool:
        """
        Проверить активность подключения
        
        Returns:
            True если подключение активно
        """
        try:
            if self._app:
                # Простая проверка - получаем имя приложения
                return bool(self._app.Name)
        except:
            pass
        
        self._connected = False
        return False
    
    def prepare_environment(self) -> None:
        """
        Подготовить окружение Photoshop
        Устанавливает предпочтительные единицы измерения
        """
        if not self._app:
            return
        
        try:
            # Pixels для ruler и type units
            self._app.preferences.rulerUnits = 1  # Pixels
            self._app.preferences.typeUnits = 1  # Pixels
            print("[PS Connection] Environment prepared (units set to pixels)")
        except Exception as e:
            print(f"[PS Connection] Warning: Failed to set units: {e}")
    
    @property
    def app(self):
        """Получить COM объект Photoshop Application"""
        return self._app
    
    @property
    def is_connected(self) -> bool:
        """Проверка подключения"""
        return self._connected and self.verify_connection()
    
    def _get_document_count_jsx(self) -> int:
        """Получить количество документов через JSX (fallback при ошибке COM)."""
        try:
            if not self._app:
                return 0
            # Используем более надежный JSX скрипт с обработкой ошибок
            script = """
                (function() {
                    try {
                        return app.documents.length;
                    } catch (e) {
                        return 0;
                    }
                })()
            """
            result = self._app.DoJavaScript(script)
            if result is not None:
                count = int(result)
                print(f"[PS Connection] JSX document count: {count}")
                return count
        except Exception as e:
            print(f"[PS Connection] JSX document count fallback failed: {e}")
        return 0

    def get_document_count(self) -> int:
        """Получить количество открытых документов (COM с fallback на JSX)."""
        # Если нет подключения, пробуем переподключиться
        if not self._app or not self.is_connected:
            if not self.connect():
                return 0
        
        if not self._app:
            return 0
        
        try:
            # Сначала пробуем Documents с большой буквы (некоторые COM-типы так экспортируют)
            docs = getattr(self._app, "Documents", None) or getattr(self._app, "documents", None)
            if docs is None:
                return self._get_document_count_jsx()
            count = getattr(docs, "Count", None)
            if isinstance(count, int):
                return count
            return len(docs)
        except Exception as e:
            print(f"[PS Connection] Failed to get document count via COM: {e}, trying JSX fallback")
            jsx_result = self._get_document_count_jsx()
            # Если JSX тоже вернул 0, возможно проблема с подключением - пробуем переподключиться
            if jsx_result == 0:
                print("[PS Connection] JSX returned 0, attempting reconnection...")
                if self.connect():
                    # Пробуем еще раз после переподключения
                    try:
                        jsx_result = self._get_document_count_jsx()
                    except:
                        pass
            return jsx_result
    
    def get_active_document_name(self) -> Optional[str]:
        """Получить имя активного документа"""
        try:
            if self._app and self.get_document_count() > 0:
                return self._app.activeDocument.name
        except:
            pass
        return None

    def _get_active_document_index_jsx(self) -> int:
        """Индекс активного документа (1-based) через JSX при ошибке COM."""
        try:
            if not self._app:
                return 0
            script = """
                (function() {
                    try {
                        if (!app.documents.length) return 0;
                        var ad = app.activeDocument;
                        if (!ad) return 0;
                        for (var i = 0; i < app.documents.length; i++) {
                            if (app.documents[i] === ad) return i + 1;
                        }
                        return 0;
                    } catch (e) {
                        return 0;
                    }
                })()
            """
            result = self._app.DoJavaScript(script)
            if result is not None:
                idx = int(result)
                if idx > 0:
                    print(f"[PS Connection] JSX active document index: {idx}")
                return idx
        except Exception as e:
            print(f"[PS Connection] JSX active document index fallback failed: {e}")
        return 0

    def get_active_document_index(self) -> int:
        """
        Получить индекс активного документа (1-based).
        Возвращает 0, если документов нет или активный документ не найден в списке.
        
        ВАЖНО: Использует JSX для надежного определения индекса, так как сравнение
        по имени не работает когда есть документы с одинаковыми именами.
        """
        # Проверяем подключение
        if not self._app or not self.is_connected:
            if not self.connect():
                return 0
        
        if not self._app:
            return 0
        
        # Всегда используем JSX версию, так как она правильно сравнивает объекты,
        # а не имена (которые могут повторяться)
        return self._get_active_document_index_jsx()
    
    def _activate_document_by_index_jsx(self, index: int) -> bool:
        """Активировать документ по индексу (1-based) через JSX при ошибке COM."""
        try:
            if not self._app or index < 1:
                return False
            
            # Сохраняем имя текущего активного документа для проверки изменения
            try:
                old_active_name = getattr(self._app.activeDocument, "name", None) if self._app.activeDocument else None
            except:
                old_active_name = None
            
            script = f"""
                (function() {{
                    try {{
                        var idx = {index};
                        if (app.documents.length >= idx && idx >= 1) {{
                            var targetDoc = app.documents[idx - 1];
                            app.activeDocument = targetDoc;
                            // Проверяем, что переключение прошло успешно
                            // Используем несколько способов проверки для надежности
                            if (app.activeDocument === targetDoc) {{
                                return true;
                            }}
                            // Альтернативная проверка по имени
                            if (app.activeDocument.name === targetDoc.name) {{
                                return true;
                            }}
                            return false;
                        }}
                        return false;
                    }} catch (e) {{
                        return false;
                    }}
                }})()
            """
            result = self._app.DoJavaScript(script)
            success = result is True or result == 1
            
            # Дополнительная проверка: если JSX вернул false, но активный документ изменился,
            # считаем активацию успешной
            if not success:
                try:
                    new_active_name = getattr(self._app.activeDocument, "name", None) if self._app.activeDocument else None
                    if old_active_name != new_active_name:
                        # Документ изменился, проверяем что это правильный документ
                        actual_idx = self._get_active_document_index_jsx()
                        if actual_idx == index:
                            print(f"[PS Connection] JSX activation succeeded (verified by index check): {index}")
                            return True
                except Exception as e:
                    print(f"[PS Connection] Post-activation verification failed: {e}")
            
            if success:
                print(f"[PS Connection] JSX successfully activated document {index}")
            else:
                print(f"[PS Connection] JSX activation returned false for document {index}")
            return success
        except Exception as e:
            print(f"[PS Connection] JSX activate document fallback failed: {e}")
        return False

    def get_open_documents(self) -> list[dict]:
        """
        Получить список открытых документов.
        Сначала используем прямой COM-доступ, чтобы polling не дёргал интерфейс Photoshop.
        JSX оставляем только как fallback.
        Returns: list of dicts {'id': int, 'name': str}
        """
        if not self._app or not self.is_connected:
            if not self.connect():
                return []

        try:
            docs = []
            collection = getattr(self._app, "Documents", None) or getattr(self._app, "documents", None)
            if collection is not None:
                count = int(getattr(collection, "Count", 0))
                for index in range(1, count + 1):
                    try:
                        doc = collection.Item(index)
                        name = str(getattr(doc, "name", "") or "")
                        doc_id = int(getattr(doc, "id"))
                        docs.append({
                            "name": name,
                            "id": doc_id,
                            "title": name,
                        })
                    except Exception:
                        continue
                return docs
        except Exception as e:
            print(f"[PS Connection] COM get_open_documents failed: {e}, falling back to JSX")

        script = """
        (function() {
            try {
                var docs = [];
                for (var i = 0; i < app.documents.length; i++) {
                    var doc = app.documents[i];
                    docs.push(doc.name + "|" + doc.id);
                }
                return docs.join(";");
            } catch(e) {
                return "";
            }
        })()
        """
        try:
            result = self._app.DoJavaScript(script)
            docs = []
            if result:
                doc_strings = result.split(";")
                for ds in doc_strings:
                    if not ds:
                        continue
                    parts = ds.split("|")
                    if len(parts) >= 2:
                        try:
                            doc_id = int(parts[1])
                            docs.append({
                                "name": parts[0],
                                "id": doc_id,
                                "title": parts[0],
                            })
                        except ValueError:
                            pass
            return docs
        except Exception as e:
            print(f"[PS Connection] Failed to get open documents: {e}")
            return []

    def get_active_document(self) -> Optional[dict]:
        """
        Получить активный документ.
        Returns: dict {'id': int, 'name': str} or None
        """
        if not self._app or not self.is_connected:
            return None

        try:
            if self.get_document_count() == 0:
                return None
            doc = getattr(self._app, "activeDocument", None)
            if doc is not None:
                return {
                    "name": str(getattr(doc, "name", "") or ""),
                    "id": int(getattr(doc, "id")),
                }
        except Exception:
            pass

        script = """
        (function() {
            try {
                if (app.documents.length === 0) return "null";
                var doc = app.activeDocument;
                return doc.name + "|" + doc.id;
            } catch(e) {
                return "null";
            }
        })()
        """
        try:
            result = self._app.DoJavaScript(script)
            if result and result != "null":
                parts = result.split("|")
                if len(parts) >= 2:
                    return {
                        "name": parts[0],
                        "id": int(parts[1]),
                    }
        except Exception:
            pass
        return None

    def activate_document_by_id(self, doc_id: int) -> bool:
        """
        Активировать документ по его внутреннему ID.
        Надежнее чем по индексу или имени.
        """
        if not self._app:
            return False

        try:
            docs = getattr(self._app, "Documents", None) or getattr(self._app, "documents", None)
            if docs is not None:
                count = int(getattr(docs, "Count", 0))
                for index in range(1, count + 1):
                    try:
                        doc = docs.Item(index)
                        if int(getattr(doc, "id")) == doc_id:
                            self._app.activeDocument = doc
                            try:
                                return int(getattr(self._app.activeDocument, "id")) == doc_id
                            except Exception:
                                return True
                    except Exception:
                        continue
        except Exception as e:
            print(f"[PS Connection] COM activate_document_by_id failed: {e}, falling back to JSX")

        script = f"""
        (function() {{
            try {{
                var targetId = {doc_id};
                if (app.documents.length === 0) return false;
                try {{
                    if (app.activeDocument.id === targetId) return true;
                }} catch(e) {{}}
                for (var i = 0; i < app.documents.length; i++) {{
                    if (app.documents[i].id === targetId) {{
                        app.activeDocument = app.documents[i];
                        return true;
                    }}
                }}
                return false;
            }} catch(e) {{
                return false;
            }}
        }})()
        """
        try:
            result = self._app.DoJavaScript(script)
            success = result is True or result == 1
            if success:
                return True
            try:
                check_script = "app.activeDocument.id"
                current_id = self._app.DoJavaScript(check_script)
                if int(current_id) == doc_id:
                    print(f"[PS Connection] Activation verified via fallback check for ID {doc_id}")
                    return True
            except Exception:
                pass
            print(f"[PS Connection] Activation failed. Result: {result}, Target: {doc_id}")
            return False
        except Exception as e:
            print(f"[PS Connection] Failed to activate doc {doc_id}: {e}")
            return False

    def activate_document_by_index(self, index: int) -> bool:
        """
        Активировать документ по индексу (1-based)

        Args:
            index: Номер документа (начиная с 1)

        Returns:
            True если документ активирован
        """
        # Проверяем подключение
        if not self._app or not self.is_connected:
            if not self.connect():
                return False

        if not self._app:
            return False

        # Всегда используем JSX версию для надежности и правильной работы
        # с документами, имеющими одинаковые имена. JSX скрипт уже проверяет
        # успешность активации внутри себя.
        return self._activate_document_by_index_jsx(index)
    
    def execute_jsx(self, jsx_code: str) -> any:
        """
        Выполнить JSX скрипт.
        Использует DoJavaScriptFile вместо DoJavaScript — запись в файл снижает риск
        краша 0xC0000409 при передаче больших строк через COM.
        """
        if not self._app:
            raise Exception("Not connected to Photoshop")
        
        import tempfile
        import os
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", suffix=".jsx", delete=False, encoding="utf-8") as f:
                f.write(jsx_code)
                tmp_path = f.name
            result = self._app.DoJavaScriptFile(tmp_path, [], 1)
            return result
        except Exception as e:
            raise Exception(f"JSX execution failed: {e}")
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass
    
    def execute_jsx_file(self, file_path: str) -> any:
        """
        Выполнить JSX из файла
        
        Args:
            file_path: Путь к .jsx файлу
            
        Returns:
            Результат выполнения
        """
        if not self._app:
            raise Exception("Not connected to Photoshop")
        
        try:
            return self._app.DoJavaScriptFile(file_path, [], 1)
        except Exception as e:
            raise Exception(f"JSX file execution failed: {e}")
