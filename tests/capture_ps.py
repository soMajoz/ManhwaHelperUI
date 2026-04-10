
import sys
import os
import win32gui
import win32con
from PIL import ImageGrab

def capture_photoshop():
    print("Capturing Photoshop window...")
    hwnd = win32gui.FindWindow(None, "Adobe Photoshop 2024")
    if not hwnd:
        # Try a partial match
        hwnds = []
        def callback(h, extra):
            if not win32gui.IsWindowVisible(h):
                return
            t = win32gui.GetWindowText(h)
            if "01.psd" in t or "Photoshop" in t:
                hwnds.append(h)
        win32gui.EnumWindows(callback, None)
        if hwnds:
            hwnd = hwnds[0]
            print(f"Found Photoshop window: {win32gui.GetWindowText(hwnd)}")
        else:
            print("Photoshop window not found.")
            return

    # Bring to front
    win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
    win32gui.SetForegroundWindow(hwnd)
    
    # Get window rect
    rect = win32gui.GetWindowRect(hwnd)
    img = ImageGrab.grab(rect)
    
    output_path = r"C:\Users\1\.gemini\antigravity\brain\d3cf28b5-14ff-437b-9a58-c99e6cd98e06\centering_proof_ps.png"
    img.save(output_path)
    print(f"Screenshot saved to {output_path}")

if __name__ == "__main__":
    capture_photoshop()
