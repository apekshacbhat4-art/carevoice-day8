
import json
import re
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load chunks
with open("data/chunks_fixed.json", "r") as f:
    chunks = json.load(f)

# Load embeddings
with open("data/embeddings_fixed.json", "r") as f:
    embedded_chunks = json.load(f)

documents = [chunk["text"] for chunk in chunks]
embeddings = np.array([chunk["embedding"] for chunk in embedded_chunks])

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# BM25 setup
def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())

tokenized_docs = [tokenize(doc) for doc in documents]
bm25 = BM25Okapi(tokenized_docs)

# Get query
query = input("Enter your question: ")

# Dense search
query_embedding = model.encode([query])
dense_scores = cosine_similarity(query_embedding, embeddings)[0]
dense_ranking = np.argsort(dense_scores)[::-1]

# BM25 search
bm25_scores = bm25.get_scores(tokenize(query))
bm25_ranking = np.argsort(bm25_scores)[::-1]

# Reciprocal Rank Fusion
rrf_scores = {}

for ranking in [dense_ranking, bm25_ranking]:
    for rank, index in enumerate(ranking, start=1):
        rrf_scores[index] = rrf_scores.get(index, 0) + 1 / (60 + rank)

# Final ranking
final_ranking = sorted(
    rrf_scores,
    key=rrf_scores.get,
    reverse=True
)[:3]

# Display results
print("\n========== HYBRID SEARCH RESULTS ==========")

for rank, index in enumerate(final_ranking, start=1):
    print(f"\nRank {rank} | RRF Score: {rrf_scores[index]:.5f}")
    print(documents[index])
    print("Source:", chunks[index].get("source"))
    print("Page:", chunks[index].get("page"))

