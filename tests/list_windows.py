
import win32gui
def cb(h, e):
    t = win32gui.GetWindowText(h)
    if t:
        print(f"HWND: {h}, TEXT: {t}")
win32gui.EnumWindows(cb, None)
