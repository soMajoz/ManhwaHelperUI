import sys
import os
try:
    from paddleocr import PaddleOCR
    print("PaddleOCR imported successfully")
except ImportError as e:
    print(f"ImportError: {e}")
except Exception as e:
    print(f"Error: {e}")

try:
    import paddle
    print(f"Paddle imported. Device: {paddle.device.get_device()}")
except Exception as e:
    print(f"Paddle error: {e}")
