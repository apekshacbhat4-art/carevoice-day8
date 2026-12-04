import json
from sentence_transformers import SentenceTransformer

# Load multilingual embedding model
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")


def embed_chunks(input_file, output_file):

    with open(input_file, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        print(f"\nNo chunks found in {input_file}")
        return

    texts = [chunk["text"] for chunk in chunks]

    # Convert chunks into multilingual vectors
    embeddings = model.encode(texts, show_progress_bar=True)

    for chunk, embedding in zip(chunks, embeddings):
        chunk["embedding"] = embedding.tolist()

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=4, ensure_ascii=False)

    print(f"\nInput: {input_file}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Vector dimensions: {embeddings.shape[1]}")
    print(f"Saved to: {output_file}")


embed_chunks(
    "data/chunks_fixed.json",
    "data/embeddings_multilingual_fixed.json"
)

embed_chunks(
    "data/chunks_floor.json",
    "data/embeddings_multilingual_floor.json"
)

print("\nMultilingual embedding completed!")
