import json
import re
import numpy as np

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.metrics.pairwise import cosine_similarity


# 1. Load multilingual embeddings

with open("data/embeddings_multilingual_fixed.json", "r", encoding="utf-8") as f:
    fixed_chunks = json.load(f)

with open("data/embeddings_multilingual_floor.json", "r", encoding="utf-8") as f:
    floor_chunks = json.load(f)

chunks = fixed_chunks + floor_chunks

documents = [chunk["text"] for chunk in chunks]

embeddings = np.array([
    chunk["embedding"] for chunk in chunks
])


# 2. Load test questions

with open("data/test_questions.json", "r", encoding="utf-8") as f:
    questions = json.load(f)


# 3. Load models

print("Loading multilingual embedding model...")

dense_model = SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2"
)

print("Loading Cross-Encoder...")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    device="cpu"
)


# 4. Tamil-to-English translations

translations = {
    "அப்பல்லோ மருத்துவமனையில் அவசரநிலைக்கான தொடர்பு எண் என்ன?":
        "What is the emergency contact number at Apollo Hospitals?",

    "அப்பல்லோ மருத்துவமனைக்கு வரும்போது நோயாளிகள் எவற்றைக் கொண்டு வர வேண்டும்?":
        "What should patients bring when coming to Apollo Hospital?",

    "அப்பல்லோ நோயாளிகளுக்கான போக்குவரத்து வசதியை எவ்வாறு வழங்குகிறது?":
        "How does Apollo provide transport for patients?",

    "மருத்துவமனையின் அவசர சிகிச்சைப் பிரிவு எத்தனை மணி நேரம் செயல்பட வேண்டும்?":
        "How many hours should a hospital emergency department function?",

    "Tata Memorial Centre-இன் நிர்வாகக் கட்டுப்பாட்டை எந்த அரசு துறை ஏற்றுக்கொண்டது?":
        "Which government department took administrative control of Tata Memorial Centre?"
}


def translate_query(query):

    if re.search(r"[\u0B80-\u0BFF]", query):

        translated = translations.get(query)

        if translated is None:
            raise ValueError(f"Translation missing for: {query}")

        print(f"Translated question: {translated}")

        return translated

    return query


# 5. BM25 keyword search

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


tokenized_docs = [tokenize(doc) for doc in documents]

bm25 = BM25Okapi(tokenized_docs)


# 6. Helper functions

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


# 7. Evaluate questions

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

    # Translate Tamil questions for keyword search and reranking
    english_query = translate_query(query)

    # Dense search uses original Tamil or English query
    query_embedding = dense_model.encode([query])

    dense_scores = cosine_similarity(
        query_embedding, embeddings
    )[0]

    dense_ranking = np.argsort(dense_scores)[::-1]

    # BM25 uses English query
    bm25_scores = bm25.get_scores(
        tokenize(english_query)
    )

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

    # Cross-Encoder reranking
    candidates = hybrid_ranking[:20]

    pairs = [
        (english_query, documents[i])
        for i in candidates
    ]

    reranker_scores = reranker.predict(pairs)

    reranked = sorted(
        zip(candidates, reranker_scores),
        key=lambda x: x[1],
        reverse=True
    )

    rerank_ranking = [i for i, score in reranked]

    # Display top results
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
        "english_translation": english_query,
        "expected_answer": expected,
        "dense_hit": dense_hit,
        "hybrid_hit": hybrid_hit,
        "rerank_hit": rerank_hit
    })


# 8. Final benchmark

total = len(questions)

print("\n" + "=" * 70)
print("MULTILINGUAL DAY 9 BENCHMARK")
print("=" * 70)

print(f"Dense: {dense_hits}/{total} = {dense_hits/total*100:.1f}%")

print(f"Hybrid: {hybrid_hits}/{total} = {hybrid_hits/total*100:.1f}%")

print(
    f"Hybrid + Reranker: "
    f"{rerank_hits}/{total} = {rerank_hits/total*100:.1f}%"
)


# 9. Save results

with open(
    "data/day9_multilingual_results.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(results, f, indent=4, ensure_ascii=False)

print("\nResults saved to data/day9_multilingual_results.json")
print("Multilingual evaluation completed!")
