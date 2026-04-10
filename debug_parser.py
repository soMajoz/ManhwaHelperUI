import re
import json

def parse_line(line):
    line = line.strip()
    print(f"DEBUG: Parsing line: {line}")
    parts = line.split(": ", 1)
    if len(parts) < 2: 
        print("DEBUG: Failed split")
        return None
    bubble_id = parts[0]
    remainder = parts[1]
    
    coords_match = re.search(r"x=([\d.]+),\s*y=([\d.]+),\s*w=([\d.]+),\s*h=([\d.]+)", remainder)
    if not coords_match: 
        print("DEBUG: Failed coords match")
        return None
    x, y, w, h = map(float, coords_match.groups())
    
    match = re.search(r'\{(.*)\}', remainder)
    if not match: 
        print("DEBUG: Failed brace match")
        return None
    
    inner = match.group(1)
    quoted = re.findall(r'"([^"]*)"', inner)
    print(f"DEBUG: Quoted parts: {quoted}")
    if len(quoted) < 2:
        print("DEBUG: Not enough quoted parts")
        return None
        
    class_name = quoted[0]
    orig_text = quoted[1]
    form_text = quoted[2] if len(quoted) > 2 else ""
    
    return bubble_id, x, y, w, h, class_name, orig_text, form_text

test_line = '59: x=214.0, y=478.0, w=342.0, h=263.0 {"speech":"Ты называешь себя наследником Лета?":"Ты называешь \\nсебя наследником \\nЛета?"}'
print(parse_line(test_line))
