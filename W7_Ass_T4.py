import os, json, re
from xmlrpc import client
from datasets import Dataset
from openai import OpenAI
from ragas import evaluate
# from ragas.metrics import (
#     faithfulness, answer_relevancy,
#     context_precision, context_recall
# )
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall
)
# client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# OpenAI API connection
# api_key = os.getenv("OPENAI_API_KEY")

# if not api_key:
#     raise ValueError("OpenAI API key is missing!")

# client = OpenAI(api_key=api_key)

# print("OpenAI API connected successfully!")

key = os.getenv("OPENAI_API_KEY")

if key:
    print("API Key found!")
else:
    print("API Key not found!")

# 1. Sample knowledge base: text, file, page
docs = [
    ("12 casual leaves per year", "leave.pdf", 1),
    ("15 sick leaves per year", "leave.pdf", 2),
    ("Office timing is 9 AM to 5 PM", "office.pdf", 1),
    ("Work from home is allowed twice a week", "office.pdf", 2),
    ("Salary is paid on the last working day", "salary.pdf", 1),
    ("Notice period is 30 days", "policy.pdf", 1),
    ("Health insurance is provided", "benefits.pdf", 1),
    ("Performance reviews happen every six months", "hr.pdf", 1)
]

# 2. Load golden dataset
with open("golden.jsonl") as f:
    golden = [json.loads(line) for line in f]

# 3. Simple retrieval
def retrieve(q, k):
    words = set(re.findall(r"\w+", q.lower()))
    ranked = sorted(
        docs,
        key=lambda d: len(words & set(d[0].lower().split())),
        reverse=True
    )
    return [d for d in ranked
            if len(words & set(d[0].lower().split())) >= 1][:k]

# 4. Generate answer
def ask(q, results):
    if not results:
        return "I don't have information on that."

    context = "\n".join(
        f"[Source: {s}, Page {p}] {t}" for t, s, p in results
    )

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "user",
            "content": f"""Answer ONLY using the context.
            If unavailable, say I don't have information on that.
            Context: {context}
            Question: {q}
            Answer:"""
        }]
    )
    return response.choices[0].message.content

# 5. Run RAG pipeline
def run_pipeline(k):
    rows = []
    for item in golden:
        results = retrieve(item["question"], k)
        answer = ask(item["question"], results)

        rows.append({
            "question": item["question"],
            "answer": answer,
            "contexts": [d[0] for d in results],
            "ground_truth": item["answer"]
        })
    return rows

# 6. RAGAS evaluation
# def evaluate_rag(rows):
#     dataset = Dataset.from_list(rows)
#     scores = evaluate(
#         dataset,
#         metrics=[
#             faithfulness,
#             answer_relevancy,
#             context_precision,
#             context_recall
#         ]
#     )
#     return scores

def evaluate_rag(rows):
    dataset = Dataset.from_list(rows)

    scores = evaluate(
        dataset,
        metrics=[
            Faithfulness(),
            AnswerRelevancy(),
            ContextPrecision(),
            ContextRecall()
        ]
    )

    return scores

# 7. Before improvement: top 2
print("\nBEFORE IMPROVEMENT")
before = run_pipeline(2)
score1 = evaluate_rag(before)
print(score1)

# 8. Find three worst questions
print("\nFAILURE ANALYSIS")
for item, result in zip(golden, before):
    if result["answer"] != item["answer"]:
        reason = (
            "Retrieval failure"
            if not result["contexts"]
            else "Generation failure"
        )
        print(item["question"], "->", reason)

# 9. Improvement: retrieve top 4 instead of top 2
print("\nAFTER IMPROVEMENT")
after = run_pipeline(4)
score2 = evaluate_rag(after)
print(score2)

# 10. Before and after comparison
print("\nCOMPARISON")
for metric in [
    "faithfulness", "answer_relevancy",
    "context_precision", "context_recall"
]:
    print(metric, "Before:", round(score1[metric], 2),
          "After:", round(score2[metric], 2))