"""Replace print(f"[...DEBUG..." calls in text_form_service.py with _qprint(f"..."""
import re

paths = [
    r"c:\Users\1\PycharmProjects\ManhwaHelperUI\application\services\text_form_service.py",
]

for p in paths:
    with open(p, "r", encoding="utf-8") as f:
        content = f.read()
    
    # Replace all print( that start with debug keywords
    # These are the patterns: print(f"[FORM]", print(f"[LAYOUT", print(f"DEBUG
    new = re.sub(r'\bprint\(f"(\[FORM\]|\[LAYOUT|\[LAYOUT_DEBUG\]|DEBUG)', r'_qprint(f"\1', content)
    new = re.sub(r"\bprint\(f'(\[FORM\]|\[LAYOUT|\[LAYOUT_DEBUG\]|DEBUG)", r"_qprint(f'\1", new)
    
    with open(p, "w", encoding="utf-8") as f:
        f.write(new)
    
    count = new.count("_qprint(")
    print(f"Done: {p} — {count} _qprint calls")
