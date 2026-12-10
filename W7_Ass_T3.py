import os, re
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from openai import OpenAI

# 1. Initialize API
app = FastAPI()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
API_KEY = os.getenv("ASK_API_KEY", "mysecret")

# 2. Sample PDF chunks with source and page
chunks = [
    {"text": "Employees get 12 casual leaves per year.",
     "source": "leave.pdf", "page": 1},
    {"text": "Employees get 15 sick leaves per year.",
     "source": "leave.pdf", "page": 2},
    {"text": "Office timing is 9 AM to 5 PM.",
     "source": "office.pdf", "page": 1},
    {"text": "Salary is paid on the last working day.",
     "source": "salary.pdf", "page": 3},
    {"text": "Notice period is 30 days.",
     "source": "policy.pdf", "page": 2},
    {"text": "Employees get health insurance.",
     "source": "benefits.pdf", "page": 1}
]

# 3. Simple retrieval
def retrieve(question, k=3):
    words = set(question.lower().split())
    results = sorted(
        chunks,
        key=lambda c: len(words & set(c["text"].lower().split())),
        reverse=True
    )
    results = [
        c for c in results
        if len(words & set(c["text"].lower().split())) >= 1
    ]
    return results[:k]

# 4. Format context with citations
def make_context(results):
    return "\n".join(
        f"[Source: {c['source']}, Page {c['page']}] {c['text']}"
        for c in results
    )

# 5. Three prompt versions
prompts = {
    "v1": "Answer the question using your knowledge.",
    "v2": "Answer ONLY using the context.",
    "v3": """Answer ONLY using the context.
    Add a citation after every factual claim using:
    [Source: filename, Page n]
    If the answer is unavailable, say:
    I don't have information on that."""
}

# 6. Generate answer
def generate(question, context, version):
    prompt = f"""
    {prompts[version]}

    Context:
    {context}

    Question: {question}
    Answer:
    """
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

# 7. Validate citations
def validate_citations(answer, results):
    citations = re.findall(
        r"\[Source:\s*([^,\]]+),\s*Page\s*(\d+)\]",
        answer
    )

    valid = {(c["source"], str(c["page"])) for c in results}

    invalid = [
        (source, page)
        for source, page in citations
        if (source.strip(), page) not in valid
    ]

    return citations, invalid

# 8. Answer questions
questions = [
    ("How many casual leaves?", True),
    ("How many sick leaves?", True),
    ("What are office timings?", True),
    ("When is salary paid?", True),
    ("What is the notice period?", True),
    ("Does the company provide insurance?", True),
    ("What is the company CEO name?", False),
    ("Who won the world cup?", False),
    ("What is the company revenue?", False),
    ("Where is the company headquarters?", False)
]

# 9. Compare three prompts
print("\nHALLUCINATION COMPARISON")

for version in ["v1", "v2", "v3"]:
    hallucinations = 0

    for question, answerable in questions:
        results = retrieve(question)
        context = make_context(results)
        answer = generate(question, context, version)

        citations, invalid = validate_citations(answer, results)

        # Unanswerable response or invalid citations
        if (not answerable and
            "don't have information" not in answer.lower()
            and "cannot answer" not in answer.lower()):
            hallucinations += 1

        if invalid:
            hallucinations += 1

    print(version, "Hallucinations:", hallucinations)

# 10. Manual faithfulness checking
print("\nFAITHFULNESS CHECK")
checks = [
    ("12 casual leaves per year", "Supported"),
    ("15 sick leaves per year", "Supported"),
    ("Office timing is 9 AM to 5 PM", "Supported"),
    ("Notice period is 30 days", "Supported"),
    ("Company revenue is 10 crore", "Not supported")
]

for claim, status in checks:
    print(claim, "->", status)

# 11. Protected POST /ask API
class Question(BaseModel):
    question: str

@app.post("/ask")
def ask(data: Question, x_api_key: str = Header(None)):
    if x_api_key != API_KEY:
        raise HTTPException(401, "Invalid API key")

    results = retrieve(data.question)

    if not results:
        raise HTTPException(404, "No relevant documents found")

    context = make_context(results)
    answer = generate(data.question, context, "v3")
    citations, invalid = validate_citations(answer, results)

    if invalid:
        raise HTTPException(502, "Invalid source citation")

    return {
        "answer": answer,
        "sources": [
            {"file": c["source"], "page": c["page"]}
            for c in results
        ]
    }