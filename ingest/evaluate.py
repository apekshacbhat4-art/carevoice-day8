import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer("all-MiniLM-L6-v2")


def evaluate(embedding_file, test_questions):

    with open(embedding_file, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    hits = 0

    chunk_embeddings = np.array([
        chunk["embedding"] for chunk in chunks
    ])

    for item in test_questions:

        question = item["question"]
        expected = item["expected_answer"].lower()

        query_embedding = model.encode([question])

        scores = cosine_similarity(
            query_embedding, chunk_embeddings
        )[0]

        top_indices = np.argsort(scores)[::-1][:3]

        retrieved_text = " ".join(
            chunks[index]["text"].lower()
            for index in top_indices
        )

        found = expected in retrieved_text

        if found:
            hits += 1

        print("\nQuestion:", question)
        print("Hit:", found)

    hit_rate = (hits / len(test_questions)) * 100

    print("\nHits:", hits, "/", len(test_questions))
    print("Hit Rate@3:", round(hit_rate, 2), "%")

    return hit_rate


with open("data/test_questions.json", "r", encoding="utf-8") as file:
    test_questions = json.load(file)

print("\n========== FIXED-SIZE EVALUATION ==========")
fixed_rate = evaluate("data/embeddings_fixed.json", test_questions)

print("\n========== HEADING-BASED EVALUATION ==========")
heading_rate = evaluate("data/embeddings_heading.json", test_questions)

print("\n========== COMPARISON ==========")
print("Fixed-size Hit Rate@3:", fixed_rate, "%")
print("Heading-based Hit Rate@3:", heading_rate, "%")
