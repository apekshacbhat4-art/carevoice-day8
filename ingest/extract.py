import pymupdf
import os
import json

PDF_FOLDER = "data/pdfs"
OUTPUT_FILE = "data/extracted.json"

documents = []

for filename in os.listdir(PDF_FOLDER):

    if filename.endswith(".pdf"):

        pdf_path = os.path.join(PDF_FOLDER, filename)
        doc = pymupdf.open(pdf_path)

        print(f"\nProcessing: {filename}")

        for page_num, page in enumerate(doc):

            text = page.get_text()

            # Use OCR if the page has no readable text
            if len(text.strip()) < 50:
                print(f"OCR on page {page_num + 1}")
                textpage = page.get_textpage_ocr(
                    language="eng",
                    dpi=200,
                    full=True
                )
                text = page.get_text(textpage=textpage)

            # Extract tables
            tables = []
            found_tables = page.find_tables()

            for table in found_tables.tables:
                tables.append(table.extract())

            documents.append({
                "source": filename,
                "page": page_num + 1,
                "text": text,
                "tables": tables
            })

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(documents, file, indent=4, ensure_ascii=False)

print("\nExtraction completed!")
print("Saved to:", OUTPUT_FILE)
