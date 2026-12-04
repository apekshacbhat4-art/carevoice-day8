
import json
import re
import numpy as np

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load data
with open("data/chunks_fixed.json", "r") as f:
    chunks = json.load(f)

with open("data/embeddings_fixed.json", "r") as f:
    embedded_chunks = json.load(f)

with open("data/test_questions.json", "r") as f:
    questions = json.load(f)

documents = [chunk["text"] for chunk in chunks]
embeddings = np.array([item["embedding"] for item in embedded_chunks])

if len(chunks) != len(embedded_chunks):
    raise ValueError("Chunks and embeddings do not match!")

# 2. Load models
print("Loading models...")

dense_model = SentenceTransformer("all-MiniLM-L6-v2")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    device="cpu"
)

# 3. Build BM25
def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())

tokenized_docs = [tokenize(doc) for doc in documents]
bm25 = BM25Okapi(tokenized_docs)

# 4. Helper functions
def normalize(text):
    return " ".join(text.lower().split())

def is_hit(expected, ranking, k=3):
    expected = normalize(expected)
    retrieved_text = " ".join(
        normalize(documents[i]) for i in ranking[:k]
    )
    return expected in retrieved_text

# 5. Evaluate all questions
dense_hits = 0
hybrid_hits = 0
rerank_hits = 0

results = []

for number, item in enumerate(questions, start=1):

    query = item["question"]
    expected = item["expected_answer"]

    print(f"\n{'=' * 60}")
    print(f"Question {number}: {query}")

    # Dense search
    query_embedding = dense_model.encode([query])

    dense_scores = cosine_similarity(
        query_embedding, embeddings
    )[0]

    dense_ranking = np.argsort(dense_scores)[::-1]

    # BM25 search
    bm25_scores = bm25.get_scores(tokenize(query))
    bm25_ranking = np.argsort(bm25_scores)[::-1]

    # RRF fusion
    rrf_scores = {}

    for ranking in [dense_ranking, bm25_ranking]:
        for rank, index in enumerate(ranking, start=1):
            rrf_scores[index] = (
                rrf_scores.get(index, 0) + 1 / (60 + rank)
            )

    hybrid_ranking = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )

    # Cross-encoder reranking: top 20 -> top 5
    candidates = hybrid_ranking[:20]

    pairs = [(query, documents[i]) for i in candidates]
    scores = reranker.predict(pairs)

    reranked = sorted(
        zip(candidates, scores),
        key=lambda x: x[1],
        reverse=True
    )

    rerank_ranking = [i for i, score in reranked[:5]]

    # Hit Rate@3
    dense_hit = is_hit(expected, dense_ranking)
    hybrid_hit = is_hit(expected, hybrid_ranking)
    rerank_hit = is_hit(expected, rerank_ranking)

    dense_hits += dense_hit
    hybrid_hits += hybrid_hit
    rerank_hits += rerank_hit

    print(f"Dense: {'HIT' if dense_hit else 'MISS'}")
    print(f"Hybrid: {'HIT' if hybrid_hit else 'MISS'}")
    print(f"Hybrid + Reranker: {'HIT' if rerank_hit else 'MISS'}")

    # DEBUG: Inspect Q3 and Q4
    if number in [3, 4]:

        print("\n========== DEBUG OUTPUT ==========")
        print("Expected answer:", expected)

        print("\n--- Dense Top 3 ---")
        for rank, index in enumerate(dense_ranking[:3], start=1):
            print(f"\nRank {rank}")
            print("Expected phrase found:",
                  normalize(expected) in normalize(documents[index]))
            print(documents[index][:500])

        print("\n--- Hybrid Top 3 ---")
        for rank, index in enumerate(hybrid_ranking[:3], start=1):
            print(f"\nRank {rank}")
            print("Expected phrase found:",
                  normalize(expected) in normalize(documents[index]))
            print(documents[index][:500])

        print("\n--- Hybrid + Reranker Top 5 ---")
        for rank, index in enumerate(rerank_ranking, start=1):
            print(f"\nRank {rank}")
            print("Expected phrase found:",
                  normalize(expected) in normalize(documents[index]))
            print(documents[index][:500])

            print("Source:", chunks[index].get("source"))
            print("Page:", chunks[index].get("page"))

# 6. Final comparison
total = len(questions)

print("\n========== FINAL BENCHMARK ==========")

print(f"Dense: {dense_hits}/{total} = {dense_hits/total*100:.1f}%")
print(f"Hybrid: {hybrid_hits}/{total} = {hybrid_hits/total*100:.1f}%")
print(f"Hybrid + Reranker: {rerank_hits}/{total} = {rerank_hits/total*100:.1f}%")

# 7. Save results
with open("data/day9_results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nResults saved to data/day9_results.json")
