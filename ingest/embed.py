import json
from sentence_transformers import SentenceTransformer

# Load the pretrained model
model = SentenceTransformer("all-MiniLM-L6-v2")


def embed_chunks(input_file, output_file):

    # Read chunks from JSON
    with open(input_file, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    # Extract the text from every chunk
    texts = [chunk["text"] for chunk in chunks]

    # Convert all chunk texts into vectors
    embeddings = model.encode(texts)

    # Attach each vector to its original chunk
    for chunk, embedding in zip(chunks, embeddings):
        chunk["embedding"] = embedding.tolist()

    # Save chunks along with their embeddings
    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=4, ensure_ascii=False)

    print(f"\nInput: {input_file}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Vector dimensions: {embeddings.shape[1]}")
    print(f"Saved to: {output_file}")


# Embed both chunking strategies
embed_chunks("data/chunks_fixed.json", "data/embeddings_fixed.json")

embed_chunks("data/chunks_heading.json", "data/embeddings_heading.json")

print("\nEmbedding completed!")
