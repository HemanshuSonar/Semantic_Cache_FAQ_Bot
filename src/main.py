import json
from time import perf_counter

from cache import search_cache, load_faqs
from logger import log_request
from llm import generate_answer, FALLBACK_MESSAGE

llm_call_count = 0

faqs = load_faqs()

context = "\n\n".join(
    f"Question: {faq['question']}\nAnswer: {faq['answer']}"
    for faq in faqs
)

def reset_llm_call_count():
    global llm_call_count
    llm_call_count = 0


def get_llm_call_count():
    return llm_call_count

def handle_question(question, threshold=0.80, use_cache=True):
    global llm_call_count

    start = perf_counter()

    # Enable or disable semantic cache
    if use_cache:
        faq, score = search_cache(question)
    else:
        faq = None
        score = -1.0

    # Cache hit
    if faq is not None and score >= threshold:
        result = {
            "status": "hit",
            "answer": faq["answer"],
            "similarity": round(score, 4),
            "faq_id": faq["id"]
        }

    # Cache miss or cache disabled
    else:
        llm_call_count += 1

        generated_answer = generate_answer(
            question, context
        ).strip()

        if generated_answer == FALLBACK_MESSAGE:
            status = "fallback"
        else:
            status = "generated"

        result = {
            "status": status,
            "answer": generated_answer,
            "similarity": round(score, 4),
            "faq_id": None
        }

    latency_ms = round(
        (perf_counter() - start) * 1000, 2
    )

    log_request(
        question=question,
        status=result["status"],
        similarity=result["similarity"],
        latency_ms=latency_ms,
        tokens_used=0
    )

    return result

if __name__ == "__main__":
    reset_llm_call_count()

    question = "What is your return policy?"

    result = handle_question(question, use_cache=True)
    print("Cache enabled:", result["status"])

    result = handle_question(question, use_cache=False)
    print("Cache disabled:", result["status"])

    print("LLM calls:", get_llm_call_count())