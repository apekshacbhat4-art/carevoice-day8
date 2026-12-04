
import json
import re
import numpy as np

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.metrics.pairwise import cosine_similarity


# 1. Load fixed-size chunks and their embeddings
with open("data/embeddings_fixed.json", "r", encoding="utf-8") as f:
    fixed_chunks = json.load(f)

# Load the additional floor-allocation chunk and embedding
with open("data/embeddings_floor.json", "r", encoding="utf-8") as f:
    floor_chunks = json.load(f)

# Combine both datasets
chunks = fixed_chunks + floor_chunks

documents = [chunk["text"] for chunk in chunks]
embeddings = np.array([chunk["embedding"] for chunk in chunks])

# Load test questions
with open("data/test_questions.json", "r", encoding="utf-8") as f:
    questions = json.load(f)


# 2. Load models
print("Loading models...")

dense_model = SentenceTransformer("all-MiniLM-L6-v2")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    device="cpu"
)


# 3. Build BM25 keyword search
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


def print_top_chunk(method, ranking):
    index = ranking[0]
    chunk = chunks[index]

    print(f"\n{method} - TOP 1")
    print(f"Source: {chunk['source']}")
    print(f"Page: {chunk['page']}")
    print(f"Text: {chunk['text'][:250]}")


# 5. Evaluate all questions
dense_hits = 0
hybrid_hits = 0
rerank_hits = 0

results = []

for number, item in enumerate(questions, start=1):

    query = item["question"]
    expected = item["expected_answer"]

    print("\n" + "=" * 70)
    print(f"Question {number}: {query}")
    print(f"Expected answer: {expected}")

    # Dense search
    query_embedding = dense_model.encode([query])

    dense_scores = cosine_similarity(
        query_embedding, embeddings
    )[0]

    dense_ranking = np.argsort(dense_scores)[::-1]

    # BM25 search
    bm25_scores = bm25.get_scores(tokenize(query))
    bm25_ranking = np.argsort(bm25_scores)[::-1]

    # Reciprocal Rank Fusion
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
    reranker_scores = reranker.predict(pairs)

    reranked = sorted(
        zip(candidates, reranker_scores),
        key=lambda x: x[1],
        reverse=True
    )

    rerank_ranking = [i for i, score in reranked]

    # Print top 1 chunk for each method
    print_top_chunk("Dense Search", dense_ranking)
    print_top_chunk("Hybrid Search", hybrid_ranking)
    print_top_chunk("Hybrid + Reranker", rerank_ranking)

    # Calculate Hit Rate@3
    dense_hit = is_hit(expected, dense_ranking)
    hybrid_hit = is_hit(expected, hybrid_ranking)
    rerank_hit = is_hit(expected, rerank_ranking)

    dense_hits += dense_hit
    hybrid_hits += hybrid_hit
    rerank_hits += rerank_hit

    print("\nHIT RATE@3")
    print(f"Dense: {'HIT' if dense_hit else 'MISS'}")
    print(f"Hybrid: {'HIT' if hybrid_hit else 'MISS'}")
    print(f"Hybrid + Reranker: {'HIT' if rerank_hit else 'MISS'}")

    results.append({
        "question": query,
        "dense_hit": dense_hit,
        "hybrid_hit": hybrid_hit,
        "rerank_hit": rerank_hit,
        "dense_top1": chunks[dense_ranking[0]]["text"],
        "hybrid_top1": chunks[hybrid_ranking[0]]["text"],
        "rerank_top1": chunks[rerank_ranking[0]]["text"]
    })


# 6. Final benchmark
total = len(questions)

print("\n" + "=" * 70)
print("FINAL DAY 9 BENCHMARK")
print("=" * 70)

print(f"Dense: {dense_hits}/{total} = {dense_hits/total*100:.1f}%")
print(f"Hybrid: {hybrid_hits}/{total} = {hybrid_hits/total*100:.1f}%")
print(
    f"Hybrid + Reranker: "
    f"{rerank_hits}/{total} = {rerank_hits/total*100:.1f}%"
)


# 7. Save results
with open("data/day9_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4, ensure_ascii=False)

print("\nResults saved to data/day9_results.json")
print("Evaluation completed!")
