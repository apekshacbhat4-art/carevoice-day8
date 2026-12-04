
import json
import re
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.metrics.pairwise import cosine_similarity

# Load chunks
with open("data/chunks_fixed.json", "r") as f:
    chunks = json.load(f)

# Load embeddings
with open("data/embeddings_fixed.json", "r") as f:
    embedded_chunks = json.load(f)

documents = [chunk["text"] for chunk in chunks]
embeddings = np.array([chunk["embedding"] for chunk in embedded_chunks])

if len(chunks) != len(embedded_chunks):
    raise ValueError("Chunks and embeddings do not match!")

# Load dense retrieval model
dense_model = SentenceTransformer("all-MiniLM-L6-v2")

# Load cross-encoder reranker
reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    device="cpu"
)

# BM25 tokenization
def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())

tokenized_docs = [tokenize(doc) for doc in documents]
bm25 = BM25Okapi(tokenized_docs)

# Get query
query = input("Enter your question: ")

# Dense search
query_embedding = dense_model.encode([query])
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

# Retrieve top 20 candidates
candidates = sorted(
    rrf_scores,
    key=rrf_scores.get,
    reverse=True
)[:20]

# Rerank candidates using cross-encoder
pairs = [(query, documents[index]) for index in candidates]
rerank_scores = reranker.predict(pairs)

# Sort by reranker scores
reranked = sorted(
    zip(candidates, rerank_scores),
    key=lambda x: x[1],
    reverse=True
)[:5]

# Display final results
print("\n========== HYBRID + RERANKER RESULTS ==========")

for rank, (index, score) in enumerate(reranked, start=1):
    print(f"\nRank {rank} | Reranker Score: {score:.4f}")
    print(documents[index])
    print("Source:", chunks[index].get("source"))
    print("Page:", chunks[index].get("page"))
