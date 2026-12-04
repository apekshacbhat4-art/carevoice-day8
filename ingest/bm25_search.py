
import json
import re
from rank_bm25 import BM25Okapi

# Load fixed-size chunks
with open("data/chunks_fixed.json", "r") as f:
    chunks = json.load(f)

# Extract text from chunks
documents = [chunk["text"] for chunk in chunks]

# Tokenize documents
def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())

tokenized_documents = [tokenize(doc) for doc in documents]

# Build BM25 model
bm25 = BM25Okapi(tokenized_documents)

# Search
query = input("Enter your question: ")

tokenized_query = tokenize(query)

scores = bm25.get_scores(tokenized_query)

# Get top 3 results
top_indices = sorted(
    range(len(scores)),
    key=lambda i: scores[i],
    reverse=True
)[:3]

for rank, index in enumerate(top_indices, start=1):
    print(f"\nRank {rank} | Score: {scores[index]:.4f}")
    print(documents[index])
    print("Source:", chunks[index].get("source"))
    print("Page:", chunks[index].get("page"))
