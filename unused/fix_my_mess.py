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
        for line in lines:
            # Regex to match "     1|" or similar
            # It seems the format is spaces, digits, then pipe
            match = re.match(r"^\s*\d+\|(.*)", line, re.DOTALL)
            if match:
                new_lines.append(match.group(1))
            else:
                # If no match, maybe it's a line I added that doesn't have the prefix?
                # or the file is mixed.
                # But looking at my previous write, I pasted the WHOLE content with prefixes.
                new_lines.append(line)
                
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(new_lines)
        print(f"Fixed {path}")
    except Exception as e:
        print(f"Error fixing {path}: {e}")

if __name__ == "__main__":
    for p in files_to_fix:
        fix_file(os.path.abspath(p))

