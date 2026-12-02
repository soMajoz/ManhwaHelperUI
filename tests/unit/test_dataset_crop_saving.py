from pathlib import Path

import cv2
import numpy as np

from utils.dataset_utils import DatasetSaver
from utils.image_utils import save_training_crop
from utils.types_struct import BubbleData


def _write_sample_image(path: Path, width: int = 64, height: int = 64) -> None:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[..., 0] = 25
    image[..., 1] = np.arange(width, dtype=np.uint8)
    image[..., 2] = np.arange(height, dtype=np.uint8)[:, None]
    success, buffer = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 0])
    assert success
    path.write_bytes(buffer.tobytes())


def test_dataset_saver_writes_lossless_png(tmp_path):
    saver = DatasetSaver(base_path=str(tmp_path / "dataset_updates"))
    image = np.full((40, 40, 3), 200, dtype=np.uint8)
    bubble = BubbleData(id=1, class_id=6, class_name="speech", x=10, y=10, w=12, h=12)

    assert saver.save_detection(image, bubble, "sample", reason="deleted") is True

    saved_images = list((tmp_path / "dataset_updates").glob("*_train/*.png"))
    saved_labels = list((tmp_path / "dataset_updates").glob("*_train/*.txt"))
    assert len(saved_images) == 1
    assert len(saved_labels) == 1
    assert saved_images[0].suffix.lower() == ".png"


def test_save_training_crop_writes_lossless_png(tmp_path):
    source = tmp_path / "source.png"
    _write_sample_image(source, width=80, height=80)

    result = save_training_crop(str(source), 40, 40, output_root=str(tmp_path / "dataset_updates"))

    assert result is not None
    result_path = Path(result)
    assert result_path.suffix.lower() == ".png"
    assert result_path.exists()
    assert result_path.with_suffix(".txt").exists()
