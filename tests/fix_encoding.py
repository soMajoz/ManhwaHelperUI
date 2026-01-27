import os


def fix_encoding(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # Logic: Encode to cp1251 to get original bytes, then decode as utf-8
    try:
        fixed_content = content.encode('cp1251').decode('utf-8')
    except UnicodeEncodeError:
        print("Error: Could not encode some characters. File might already be mixed.")
        return

    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(fixed_content)
    print(f"Successfully fixed encoding for {file_path}")


# Replace with your actual file path
fix_encoding("../UI/main_window.py")
