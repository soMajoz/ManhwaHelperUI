
import os
import sys
from docx import Document

def read_docx(path):
    if not os.path.exists(path):
        print(f"File {path} not found.")
        return
    
    doc = Document(path)
    for i, para in enumerate(doc.paragraphs):
        text = para.text.strip()
        if text:
            print(f"L{i+1}: {text}")

if __name__ == "__main__":
    read_docx(r"C:\Users\1\Downloads\редакт 171.docx")
