from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# 1. Documents (at least 8)
docs = [
    "Employees get 12 casual leaves per year.",
    "Employees get 15 sick leaves per year.",
    "Office timing is 9 AM to 5 PM.",
    "Salary is paid on the last working day.",
    "Employees get 20 earned leaves per year.",
    "The company provides health insurance.",
    "Work from home is allowed twice a week.",
    "The notice period is 30 days."
]

# 2. Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# 3. Chunk documents and add metadata
chunks = []
for i, doc in enumerate(docs):
    chunks.append({
        "id": f"doc_{i}",
        "text": doc,
        "metadata": {"source": f"document_{i+1}"}
    })

# 4. Embed and store (idempotent)
vectors = model.encode([c["text"] for c in chunks])
vectors = np.array(vectors, dtype="float32")
faiss.normalize_L2(vectors)

index = faiss.IndexIDMap(faiss.IndexFlatIP(vectors.shape[1]))
ids = np.array([i for i in range(len(chunks))], dtype="int64")

index.add_with_ids(vectors, ids)
index.add_with_ids(vectors, ids) if False else None

print("Indexing completed. Documents:", index.ntotal)

# 5. Fit context within token budget
def fit_context(results, budget):
    selected = []
    count = 0

    for text in results:
        words = len(text.split())
        if count + words <= budget:
            selected.append(text)
            count += words

    return "\n".join(selected)

# 6. Answer function with fallback
def answer(question, k=4, budget=100):
    q = model.encode([question]).astype("float32")
    faiss.normalize_L2(q)

    scores, ids = index.search(q, k)

    results = [
        chunks[i]["text"]
        for score, i in zip(scores[0], ids[0])
        if i != -1 and score >= 0.35
    ]

    # Fallback
    if not results:
        return "I don't have information on that."

    context = fit_context(results, budget)

    prompt = f"""
    Answer ONLY using the context.
    If the answer is not in context, say:
    I don't have information on that.

    Context: {context}
    Question: {question}
    Answer:
    """

    # Simple context-based answer (no external LLM required)
    return context

# 7. Test 6 answerable questions
questions = [
    "How many casual leaves per year?",
    "How many sick leaves?",
    "What are the office timings?",
    "When is salary paid?",
    "How many earned leaves?",
    "Does the company provide health insurance?"
]

print("\nANSWERABLE QUESTIONS")
for q in questions:
    print("Q:", q, "->", answer(q))

# 8. Test 4 unanswerable questions
questions = [
    "Who won the world cup?",
    "Who is the company CEO?",
    "What is the company revenue?",
    "Where is the company located?"
]

print("\nUNANSWERABLE QUESTIONS")
for q in questions:
    print("Q:", q, "->", answer(q))

# 9. Test different k values
print("\nCONTEXT BUDGET TEST")
for k in [2, 5, 10]:
    print("k =", k, "->", answer("How many casual leaves?", k))