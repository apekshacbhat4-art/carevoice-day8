import fitz
import os

folder = "data/pdfs"

for filename in os.listdir(folder):
    if filename.endswith(".pdf"):
        doc = fitz.open(os.path.join(folder, filename))

        print("\nPDF:", filename)
        print("Pages:", len(doc))

        for page_num, page in enumerate(doc):
            text = page.get_text()
            print(f"\nPage {page_num + 1}:")
            print(text[:500])
