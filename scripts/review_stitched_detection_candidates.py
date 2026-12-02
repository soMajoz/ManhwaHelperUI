from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


MANIFEST_PATH = Path(r"D:\detect_bubble_dataset\stitched_review_queue_v1\candidates.json")
DECISIONS_PATH = Path(r"D:\detect_bubble_dataset\stitched_review_queue_v1\decisions.json")


class ReviewWindow(QMainWindow):
    def __init__(self, manifest_path: Path, decisions_path: Path) -> None:
        super().__init__()
        self.manifest_path = manifest_path
        self.decisions_path = decisions_path
        self.candidates = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.decisions = self._load_decisions()
        self.filtered_indices = [idx for idx, item in enumerate(self.candidates) if str(item["candidate_id"]) not in self.decisions]
        self.position = 0

        self.setWindowTitle("Stitched Detection Reviewer")
        self.resize(1200, 980)
        self._build_ui()
        self._bind_shortcuts()
        self._render()

    def _build_ui(self) -> None:
        root = QWidget()
        layout = QVBoxLayout(root)

        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("font-size: 14px; font-weight: 600;")
        layout.addWidget(self.status_label)

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(800, 700)
        self.image_label.setStyleSheet("background: #1e1e1e; border: 1px solid #444;")
        layout.addWidget(self.image_label, stretch=1)

        self.meta_label = QLabel()
        self.meta_label.setWordWrap(True)
        self.meta_label.setStyleSheet("font-size: 13px;")
        layout.addWidget(self.meta_label)

        button_row = QHBoxLayout()
        self.keep_button = QPushButton("Оставить [K]")
        self.delete_button = QPushButton("Удалить [D]")
        self.small_button = QPushButton("Мелкое / взять маленький кроп [S]")
        self.back_button = QPushButton("Назад [Backspace]")

        self.keep_button.clicked.connect(lambda: self._save_decision("keep"))
        self.delete_button.clicked.connect(lambda: self._save_decision("delete"))
        self.small_button.clicked.connect(lambda: self._save_decision("small_crop"))
        self.back_button.clicked.connect(self._go_back)

        for button in [self.keep_button, self.delete_button, self.small_button, self.back_button]:
            button_row.addWidget(button)
        layout.addLayout(button_row)
        self.setCentralWidget(root)

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence("K"), self, activated=lambda: self._save_decision("keep"))
        QShortcut(QKeySequence("D"), self, activated=lambda: self._save_decision("delete"))
        QShortcut(QKeySequence("S"), self, activated=lambda: self._save_decision("small_crop"))
        QShortcut(QKeySequence(Qt.Key.Key_Backspace), self, activated=self._go_back)

    def _load_decisions(self) -> dict[str, dict]:
        if not self.decisions_path.exists():
            return {}
        return json.loads(self.decisions_path.read_text(encoding="utf-8"))

    def _persist_decisions(self) -> None:
        self.decisions_path.write_text(json.dumps(self.decisions, ensure_ascii=False, indent=2), encoding="utf-8")

    def _current_item(self) -> dict | None:
        if self.position >= len(self.filtered_indices):
            return None
        return self.candidates[self.filtered_indices[self.position]]

    def _render(self) -> None:
        item = self._current_item()
        if item is None:
            self.status_label.setText("Все кандидаты обработаны.")
            self.meta_label.setText(f"Решений сохранено: {len(self.decisions)}")
            self.image_label.clear()
            return

        remaining = len(self.filtered_indices) - self.position
        total = len(self.filtered_indices)
        self.status_label.setText(
            f"Кандидат {self.position + 1}/{total} | осталось {remaining} | "
            f"id={item['candidate_id']} | recommendation={item['recommended_action']}"
        )

        preview_path = Path(item["preview_path"])
        image = cv2.imread(str(preview_path))
        if image is None:
            self.image_label.setText(f"Не удалось открыть preview:\n{preview_path}")
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            h, w, _ = rgb.shape
            qimage = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888)
            pixmap = QPixmap.fromImage(qimage)
            self.image_label.setPixmap(
                pixmap.scaled(
                    self.image_label.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

        bbox = item["bbox_xywh"]
        self.meta_label.setText(
            "\n".join(
                [
                    f"page: {item['page_path']}",
                    f"class: {item['class_name']} ({item['class_id']}) | conf={item['confidence']:.3f} | text_hits={item['text_hits']}",
                    f"bbox_xywh: [{bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f}]",
                    f"preview_bounds: {item['preview_bounds']}",
                ]
            )
        )

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._render()

    def _save_decision(self, action: str) -> None:
        item = self._current_item()
        if item is None:
            return
        key = str(item["candidate_id"])
        self.decisions[key] = {
            "action": action,
            "candidate_id": item["candidate_id"],
            "page_path": item["page_path"],
            "bbox_xywh": item["bbox_xywh"],
            "class_name": item["class_name"],
            "class_id": item["class_id"],
            "preview_path": item["preview_path"],
        }
        self._persist_decisions()
        self.position += 1
        self._render()

    def _go_back(self) -> None:
        if self.position <= 0:
            return
        previous_index = self.filtered_indices[self.position - 1]
        previous_item = self.candidates[previous_index]
        self.decisions.pop(str(previous_item["candidate_id"]), None)
        self._persist_decisions()
        self.position -= 1
        self._render()


def main() -> int:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")
    app = QApplication(sys.argv)
    window = ReviewWindow(MANIFEST_PATH, DECISIONS_PATH)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
