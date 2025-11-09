#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from docx import Document
import sys

def extract_text_from_docx(docx_path):
    """استخراج النص من ملف Word"""
    try:
        doc = Document(docx_path)
        full_text = []
        
        for para in doc.paragraphs:
            if para.text.strip():
                full_text.append(para.text)
        
        # استخراج النص من الجداول
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        full_text.append(cell.text)
        
        return '\n'.join(full_text)
    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == "__main__":
    docx_path = "/vercel/sandbox/uploads/imis1.1.docx"
    text = extract_text_from_docx(docx_path)
    print(text)
