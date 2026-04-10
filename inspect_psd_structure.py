
import os
import sys
import glob
from psd_tools import PSDImage

PSD_ROOT = r"D:\resources\psds"

def inspect_first_psd():
    psd_files = []
    for ext in ["*.psd", "*.psb"]:
        psd_files.extend(glob.glob(os.path.join(PSD_ROOT, "**", ext), recursive=True))
    if not psd_files:
        print("No PSDs found.")
        return

    target = psd_files[0]
    print(f"Inspecting: {target}")
    
    psd = PSDImage.open(target)
    
    print(f"Size: {psd.size}")
    print("Layer Tree:")
    for layer in psd.descendants():
        print(f"  Name: {layer.name}, Kind: {layer.kind}, Visible: {layer.visible}, Size: {layer.size}, BBox: {layer.bbox}")

    print("\nRoot Layers:")
    for i, layer in enumerate(psd):
        print(f"  [{i}] {layer.name} ({layer.kind})")

if __name__ == "__main__":
    inspect_first_psd()
