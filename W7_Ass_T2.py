from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
import numpy as np, time

# 1. Documents with metadata
docs = [
    ("Casual leave is 12 days per year.", "HR", 2025),
    ("Sick leave is 15 days per year.", "HR", 2025),
    ("Annual salary review happens in April.", "HR", 2025),
    ("Notice period is 30 days.", "HR", 2025),
    ("Office starts at 9 AM.", "Admin", 2025),
    ("Employees can work remotely twice weekly.", "IT", 2025),
    ("Python is used for backend development.", "IT", 2025),
    ("SQL stores and manages relational data.", "IT", 2025),
    ("Project deadline is December 20.", "Project", 2025),
    ("Company provides health insurance.", "HR", 2025),
    ("The company was established in 2010.", "Admin", 2025),
    ("Performance reviews happen every six months.", "HR", 2025),
    ("Casual leave was 10 days per year.", "HR", 2022)
]

texts = [d[0] for d in docs]
tokens = [t.lower().split() for t in texts]

# 2. Load embedding and reranking models
model = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

vectors = model.encode(texts, normalize_embeddings=True)
bm25 = BM25Okapi(tokens)

# 3. Twelve questions (6 exact + 6 meaning-based)
questions = [
    ("How many casual leave days?", 0),
    ("How many sick leave days?", 1),
    ("When is salary review?", 2),
    ("What is the notice period?", 3),
    ("What time does office start?", 4),
    ("How often can employees work remotely?", 5),
    ("Which language is used for backend development?", 6),
    ("What is SQL used for?", 7),
    ("When is the project deadline?", 8),
    ("What employee medical benefit is available?", 9),
    ("When was the company founded?", 10),
    ("How frequently are performance reviews conducted?", 11)
]

# 4. Retrieval functions
def bm_search(q):
    scores = bm25.get_scores(q.lower().split())
    return np.argsort(scores)[::-1]

def vec_search(q):
    v = model.encode([q], normalize_embeddings=True)[0]
    return np.argsort(vectors @ v)[::-1]

# 5. Reciprocal Rank Fusion
def rrf(*rankings):
    scores = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, 1):
            scores[idx] = scores.get(idx, 0) + 1/(60+rank)
    return sorted(scores, key=scores.get, reverse=True)

# 6. Query rewriting (3 alternative phrasings)
def rewrite(q):
    return [q, "Explain " + q, "What information is available about " + q]

def hybrid(q):
    return rrf(bm_search(q), vec_search(q))

def rewritten_hybrid(q):
    rankings = []
    for query in rewrite(q):
        rankings.extend([bm_search(query), vec_search(query)])
    return rrf(*rankings)

# 7. Cross-encoder reranking: top 50 -> top 5
def rerank(q, candidates):
    candidates = candidates[:50]
    pairs = [(q, texts[i]) for i in candidates]
    scores = reranker.predict(pairs)
    return [candidates[i] for i in np.argsort(scores)[::-1]][:5]

# 8. Hit@3 evaluation
def hit3(search):
    return sum(
        correct in search(q)[:3] for q, correct in questions
    ) / len(questions)

bm_hit = hit3(bm_search)
vec_hit = hit3(vec_search)
hy_hit = hit3(hybrid)
rr_hit = hit3(lambda q: rerank(q, hybrid(q)))

print("\nHIT@3 RESULTS")
print(f"BM25: {bm_hit:.2f}")
print(f"Vector: {vec_hit:.2f}")
print(f"Hybrid: {hy_hit:.2f}")
print(f"Hybrid + Rerank: {rr_hit:.2f}")

# 9. Print correct chunk rank before and after reranking
print("\nRERANKING RESULTS")
for q, correct in questions[:10]:
    before = hybrid(q)[:50]
    after = rerank(q, before)
    print(q, "Before:", before.index(correct)+1,
          "After:", after.index(correct)+1 if correct in after else "Not in top 5")

# 10. Compare query rewriting and latency
start = time.time()
normal = [hybrid(q) for q, _ in questions]
normal_time = time.time() - start

start = time.time()
rewritten = [rewritten_hybrid(q) for q, _ in questions]
rewrite_time = time.time() - start

normal_hit = sum(c in r[:3] for r, (_, c) in zip(normal, questions))/12
rewrite_hit = sum(c in r[:3] for r, (_, c) in zip(rewritten, questions))/12

print("\nQUERY REWRITING")
print("Normal Hit@3:", round(normal_hit, 2))
print("Rewritten Hit@3:", round(rewrite_hit, 2))
print("Normal latency:", round(normal_time, 3), "seconds")
print("Rewrite latency:", round(rewrite_time, 3), "seconds")

# 11. Metadata filtering
def filtered_search(q, department, year):
    allowed = [
        i for i, (_, dep, yr) in enumerate(docs)
        if dep == department and yr >= year
    ]
    ranking = hybrid(q)
    return [i for i in ranking if i in allowed]

print("\nMETADATA FILTERING")
q = "How many casual leave days?"
print("Without filter:", texts[hybrid(q)[0]])
result = filtered_search(q, "HR", 2024)
print("With filter:", texts[result[0]])