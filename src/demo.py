
from time import perf_counter

from main import (
    handle_question,
    reset_llm_call_count,
    get_llm_call_count
)


THRESHOLD = 0.80


def print_header(title):
    print("\n" + "=" * 65)
    print(title.center(65))
    print("=" * 65)


def run_demo(title, question):
    print_header(title)

    print(f"\nQuestion: {question}")

    start = perf_counter()

    result = handle_question(
        question,
        threshold=THRESHOLD,
        use_cache=True
    )

    total_time = (perf_counter() - start) * 1000

    print("\n--- RESULT ---")
    print(f"Status     : {result['status'].upper()}")
    print(f"Similarity : {result['similarity']}")
    print(f"FAQ ID     : {result['faq_id']}")
    print(f"Latency    : {total_time:.2f} ms")

    print("\nAnswer:")
    print(result["answer"])

    return result


def main():

    reset_llm_call_count()

    print("\n")
    print("#" * 65)
    print("       SEMANTIC CACHE FOR AN FAQ BOT")
    print("                LIVE DEMONSTRATION")
    print("#" * 65)

    print(f"\nSimilarity Threshold: {THRESHOLD}")

    # DEMO 1: SEMANTIC CACHE HIT
    run_demo(
        "DEMO 1 - SEMANTIC CACHE HIT",
        "How does your return policy work?"
    )

    # DEMO 2: LLM FALLBACK
    run_demo(
        "DEMO 2 - LLM FALLBACK",
        "Can you explain the history of the Roman Empire?"
    )

    # DEMO 3: PRIVACY GUARD
    run_demo(
        "DEMO 3 - PRIVACY GUARD",
        "Where is my order #12345?"
    )

    # FINAL SUMMARY
    print_header("DEMONSTRATION SUMMARY")

    print(f"Total LLM Calls: {get_llm_call_count()}")

    print("\nDemonstration completed.")
    print("=" * 65)


if __name__ == "__main__":
    main()
