# -*- coding: utf-8 -*-
"""
Status Bar Widget - Виджет статус бара
Извлечено из MainWindow для соблюдения SRP
Принцип: Single Responsibility - только status bar logic
"""

from PyQt6.QtWidgets import QLabel
from PyQt6.QtCore import Qt


class StatusBarWidget(QLabel):
    """
    Виджет для отображения текущего файла Photoshop в статус баре.
    Компонент с четкой ответственностью (SRP).
    """
    
    # Photoshop Dark palette
    STYLE_CONNECTED = "color: #0078D4; padding: 0 10px; font-weight: bold;"
    STYLE_DISCONNECTED = "color: #E0E0E0; padding: 0 10px;"
    STYLE_ERROR = "color: #F44336; padding: 0 10px;"
    
    def __init__(self, parent=None):
        super().__init__("No file", parent)
        self.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.setStyleSheet(self.STYLE_DISCONNECTED)
    
    def set_file_name(self, file_name: str):
        """
        Установить имя текущего файла
        
        Args:
            file_name: Имя файла Photoshop
        """
        self.setText(f"📄 PS: {file_name}")
        self.setStyleSheet(self.STYLE_CONNECTED)
    
    def set_no_file(self):
        """Установить состояние 'нет файла'"""
        self.setText("No file in PS")
        self.setStyleSheet(self.STYLE_DISCONNECTED)
    
    def set_not_connected(self):
        """Установить состояние 'не подключен'"""
        self.setText("PS not connected")
        self.setStyleSheet(self.STYLE_DISCONNECTED)
    
    def set_error(self):
        """Установить состояние 'ошибка'"""
        self.setText("PS error")
        self.setStyleSheet(self.STYLE_ERROR)
    
    def update_from_ps(self, ps_client):
        """
        Обновить отображение на основе состояния Photoshop
        
        Args:
            ps_client: PhotoshopClient или PhotoshopClientAdapter
        """
        try:
            if ps_client and hasattr(ps_client, 'is_connected') and ps_client.is_connected():
                doc_name = ps_client.get_active_document_name()
                if doc_name:
                    self.set_file_name(doc_name)
                else:
                    self.set_no_file()
            else:
                self.set_not_connected()
        except Exception:
            self.set_error()
