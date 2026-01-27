import re
import os

path = r"UI/main_window.py"
print(f"Fixing {path}...")

try:
    # Read with utf-8-sig to handle BOM automatically
    with open(path, "r", encoding="utf-8-sig") as f:
        lines = f.readlines()
    
    new_lines = []
    for line in lines:
        # Check if line starts with typical line number pattern
        match = re.match(r"^\s*\d+\|(.*)", line, re.DOTALL)
        if match:
            new_lines.append(match.group(1))
        else:
            new_lines.append(line)
            
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(new_lines)
    print(f"Fixed {path}")

except Exception as e:
    print(f"Error fixing {path}: {e}")

