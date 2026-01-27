import re
import os

files_to_fix = [
    r"UI/main_window.py",
    r"utils/ps_bridge.py",
    r"UI/workers.py",
    r"utils/ocr.py"
]

def fix_file(path):
    print(f"Fixing {path}...")
    try:
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        
        new_lines = []
        changed = False
        for line in lines:
            # Check if line starts with typical line number pattern
            # e.g. "     1|..." or "1|" or "   100|"
            match = re.match(r"^\s*\d+\|(.*)", line, re.DOTALL)
            if match:
                new_lines.append(match.group(1))
                changed = True
            else:
                new_lines.append(line)
        
        if changed:
            with open(path, "w", encoding="utf-8") as f:
                f.writelines(new_lines)
            print(f"Fixed {path} (found matches)")
        else:
            print(f"No changes for {path} - maybe pattern didn't match?")
            # Debug first line
            if lines:
                print(f"First line repr: {repr(lines[0])}")

    except Exception as e:
        print(f"Error fixing {path}: {e}")

if __name__ == "__main__":
    for p in files_to_fix:
        fix_file(os.path.abspath(p))

