# -*- coding: utf-8 -*-
from PyQt6.QtWidgets import QTabBar
from PyQt6.QtCore import pyqtSignal, Qt, QSize

class DocumentTabBar(QTabBar):
    """
    A custom TabBar to display open Photoshop documents.
    """
    document_activated = pyqtSignal(int) # document_id

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDrawBase(False)
        self.setExpanding(False)
        self.setMovable(False)
        self.setTabsClosable(False)
        self.setShape(QTabBar.Shape.RoundedNorth)
        # Store document IDs: index -> doc_id
        self._doc_ids = {} 
        
        # Connect internal signal
        self.currentChanged.connect(self._on_tab_changed)

        # Style
        self.setStyleSheet("""
            QTabBar {
                background: #202020;
                min-height: 28px;
            }
            QTabBar::tab {
                background: #2b2b2b;
                color: #888;
                padding: 6px 12px;
                margin-right: 2px;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
                min-width: 80px;
                font-size: 11px;
            }
            QTabBar::tab:selected {
                background: #404040;
                color: #fff;
                font-weight: bold;
                border-bottom: 2px solid #0078d4;
            }
            QTabBar::tab:hover:!selected {
                background: #333;
                color: #aaa;
            }
        """)

    def update_documents(self, documents: list[dict], active_id: int):
        """
        Update the tabs based on the list of documents.
        documents: list of dicts {'id': int, 'title': str, ...}
        active_id: id of the currently active document
        """
        # print(f"[DocumentTabBar] Updating with {len(documents)} docs. Active: {active_id}")
        # 1. Check if we need to rebuild tabs
        # For simplicity, we can rebuild if count differs or IDs differ.
        # But to preserve state/animation, smart diffing is better. 
        # For now, let's do a full rebuild if list length or content changes significantly, 
        # or just try to update in place.
        
        current_ids = [self._doc_ids.get(i) for i in range(self.count())]
        new_ids = [doc['id'] for doc in documents]
        
        if current_ids != new_ids:
            # Rebuild
            block = self.blockSignals(True) # Prevent triggering activation during update
            # self.clear() # QTabBar doesn't have clear()
            while self.count() > 0:
                self.removeTab(0)
            self._doc_ids.clear()
            
            for doc in documents:
                idx = self.addTab(doc.get('title', 'Untitled'))
                self._doc_ids[idx] = doc['id']
                self.setTabData(idx, doc['id']) # Store ID in data too
                
                # Set tooltip
                self.setTabToolTip(idx, doc.get('name', ''))
            
            self.blockSignals(block)

        # 2. Set active tab
        for idx in range(self.count()):
            if self._doc_ids.get(idx) == active_id:
                if self.currentIndex() != idx:
                    block = self.blockSignals(True)
                    self.setCurrentIndex(idx)
                    self.blockSignals(block)
                break

    def _on_tab_changed(self, index: int):
        """Handle tab click."""
        if index >= 0:
             doc_id = self._doc_ids.get(index)
             if doc_id is not None:
                 self.document_activated.emit(doc_id)
