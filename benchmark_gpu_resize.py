import cv2
import torch
import torch.nn.functional as F
import time
import numpy as np

def benchmark_resize(image_path):
    print(f"Loading image: {image_path}")
    img = cv2.imread(image_path)
    if img is None:
        print("Failed to load image.")
        return

    img_h, img_w = img.shape[:2]
    TARGET_WIDTH = 720
    scale_factor = img_w / float(TARGET_WIDTH)
    new_width = TARGET_WIDTH
    new_height = int(img_h / scale_factor)

    print(f"Original shape: {img.shape}")
    print(f"Target shape: ({new_height}, {new_width})")

    # CPU Resize
    start_time = time.time()
    cpu_resized = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)
    cpu_time = time.time() - start_time
    print(f"CPU Resize time: {cpu_time:.4f}s")

    # GPU Resize (PyTorch)
    # Note: Host to Device transfer is part of the cost if we start from numpy
    try:
        start_time = time.time()
        # Transfer to GPU (BGR to RGB and HWC to BCHW)
        # We'll stick to BGR for consistency with OpenCV
        gpu_img = torch.from_numpy(img).to('cuda')
        gpu_img = gpu_img.permute(2, 0, 1).unsqueeze(0).float() # BCHW
        
        # Resize on GPU
        # area interpolation is better for downscaling, but F.interpolate uses bilinear/bicubic/etc.
        # we'll use bilinear for speed or bicubic for quality. 
        # Actually torch has 'area' too!
        gpu_resized = F.interpolate(gpu_img, size=(new_height, new_width), mode='area')
        
        # Transfer back to CPU
        result_gpu = gpu_resized.squeeze(0).permute(1, 2, 0).byte().cpu().numpy()
        gpu_total_time = time.time() - start_time
        
        # Just the interpolation time
        torch.cuda.synchronize()
        start_interp = time.time()
        gpu_resized_only = F.interpolate(gpu_img, size=(new_height, new_width), mode='area')
        torch.cuda.synchronize()
        interp_time = time.time() - start_interp
        
        print(f"GPU Resize total time (inc transfer): {gpu_total_time:.4f}s")
        print(f"GPU Interpolation only time: {interp_time:.4f}s")
        print(f"Speedup (total): {cpu_time / gpu_total_time:.2f}x")
        
        # Save a comparison
        # cv2.imwrite("cpu_resized.jpg", cpu_resized)
        # cv2.imwrite("gpu_resized.jpg", result_gpu)
        
    except Exception as e:
        print(f"GPU Resize failed: {e}")

if __name__ == "__main__":
    import os
    if os.path.exists("temp_scan.png"):
        benchmark_resize("temp_scan.png")
    else:
        print("temp_scan.png not found. Please provide an image for benchmarking.")
