import ultralytics
import os

root = os.path.dirname(ultralytics.__file__)
print(f"Searching in: {root}")

found = False
for dirpath, dirnames, filenames in os.walk(root):
    for filename in filenames:
        if filename.endswith(".py"):
            filepath = os.path.join(dirpath, filename)
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    if "class DFLoss" in f.read():
                        print(f"Found DFLoss in: {filepath}")
                        found = True
            except Exception as e:
                print(f"Error reading {filepath}: {e}")

if not found:
    print("DFLoss class not found in package.")
