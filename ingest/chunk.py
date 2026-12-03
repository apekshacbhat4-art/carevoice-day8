import json
import os

INPUT_FILE = "data/extracted.json"

# Load extracted PDF content
with open(INPUT_FILE, "r", encoding="utf-8") as file:
    documents = json.load(file)


# STRATEGY A: Fixed-size chunking
def fixed_size_chunk(text, chunk_size=1000, overlap=150):

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# STRATEGY B: Heading-based chunking
def heading_based_chunk(text):

    chunks = []
    current_chunk = []

    for line in text.splitlines():

        line = line.strip()

        if not line:
            continue

        is_heading = (
            len(line) < 100
            and not line.endswith((".", ",", ";"))
            and (line.isupper() or line.istitle())
        )

        if is_heading and current_chunk:
            chunks.append("\n".join(current_chunk))
            current_chunk = []

        current_chunk.append(line)

    if current_chunk:
        chunks.append("\n".join(current_chunk))

    return chunks


fixed_results = []
heading_results = []

for document in documents:

    text = document["text"]

    # Include extracted tables as text
    for table in document["tables"]:
        for row in table:
            text += "\n" + " | ".join(str(cell or "") for cell in row)

    fixed_chunks = fixed_size_chunk(text)
    heading_chunks = heading_based_chunk(text)

    for chunk in fixed_chunks:
        fixed_results.append({
            "source": document["source"],
            "page": document["page"],
            "text": chunk
        })

    for chunk in heading_chunks:
        heading_results.append({
            "source": document["source"],
            "page": document["page"],
            "text": chunk
        })


os.makedirs("data", exist_ok=True)

with open("data/chunks_fixed.json", "w", encoding="utf-8") as file:
    json.dump(fixed_results, file, indent=4, ensure_ascii=False)

with open("data/chunks_heading.json", "w", encoding="utf-8") as file:
    json.dump(heading_results, file, indent=4, ensure_ascii=False)


print("Fixed-size chunks:", len(fixed_results))
print("Heading-based chunks:", len(heading_results))
print("Chunking completed!")
