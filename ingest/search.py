import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


# Load chunks and their embeddings
def load_chunks(filename):
    with open(filename, "r", encoding="utf-8") as file:
        return json.load(file)


fixed_chunks = load_chunks("data/embeddings_fixed.json")
heading_chunks = load_chunks("data/embeddings_heading.json")


# Our 10 test questions
questions = [
    "What is the emergency contact number at Apollo Hospitals?",
    "What should patients bring when coming to Apollo Hospital?",
    "How does Apollo provide transport for patients?",
    "What services and facilities are available on different floors at Apollo?",
    "How many hours should a hospital emergency department function?",
    "Can a hospital refuse treatment to a patient requiring emergency care?",
    "What are the four triage zones used in emergency services?",
    "When was Tata Memorial Centre founded?",
    "Which government department took administrative control of Tata Memorial Centre?",
    "What assistance is available at the TMH hospital helpdesk?"
]


# Search for the most similar chunks
def search(query, chunks):

    query_embedding = model.encode([query])

    chunk_embeddings = np.array([
        chunk["embedding"] for chunk in chunks
    ])

    scores = cosine_similarity(query_embedding, chunk_embeddings)[0]

    top_indices = np.argsort(scores)[::-1][:3]

    results = []

    for index in top_indices:
        results.append({
            "score": float(scores[index]),
            "source": chunks[index]["source"],
            "page": chunks[index]["page"],
            "text": chunks[index]["text"]
        })

    return results


# Search using both strategies
for question in questions:

    print("\n" + "=" * 70)
    print("QUESTION:", question)

    print("\nFIXED-SIZE RESULTS:")

    for result in search(question, fixed_chunks):
        print("\nScore:", round(result["score"], 3))
        print("Source:", result["source"])
        print("Page:", result["page"])
        print("Text:", result["text"][:300])

    print("\nHEADING-BASED RESULTS:")

    for result in search(question, heading_chunks):
        print("\nScore:", round(result["score"], 3))
        print("Source:", result["source"])
        print("Page:", result["page"])
        print("Text:", result["text"][:300])
