import json
from pathlib import Path
from time import perf_counter

from cache import build_cache
from main import handle_question, reset_llm_call_count, get_llm_call_count

TEST_PATH = Path(__file__).resolve().parent.parent / 'data' / 'test_set.json'


def evaluate_threshold(threshold, use_cache=True):
    reset_llm_call_count()

    with TEST_PATH.open('r', encoding='utf-8') as file:
        test_set = json.load(file)

    if not isinstance(test_set, list) or len(test_set) != 100:
        raise ValueError('test_set.json must contain exactly 100 questions')

    if use_cache:
        build_cache()

    hits = misses = false_hits = 0
    total_latency_ms = 0.0

    for case in test_set:
        start = perf_counter()
        result = handle_question(
            case['question'], threshold=threshold, use_cache=use_cache
        )
        total_latency_ms += (perf_counter() - start) * 1000

        status = result['status']
        if status == 'hit':
            hits += 1
            if result.get('faq_id') != case['expected_faq_id']:
                false_hits += 1
        elif status in ('generated', 'fallback'):
            misses += 1
        else:
            raise ValueError(f'Unexpected status: {status!r}')

    llm_calls = get_llm_call_count()
    total = len(test_set)
    assert hits + misses == total
    assert false_hits <= hits

    return {
        'threshold': threshold,
        'use_cache': use_cache,
        'total_questions': total,
        'cache_hits': hits,
        'cache_misses': misses,
        'false_cache_hits': false_hits,
        'cache_hit_rate': round(hits / total * 100, 2),
        'llm_calls': llm_calls,
        'average_latency_ms': round(total_latency_ms / total, 2),
    }


if __name__ == "__main__":
    thresholds = [0.75, 0.80, 0.85, 0.90, 0.95]

    for threshold in thresholds:
        result = evaluate_threshold(
            threshold,
            use_cache=True
        )

        print(json.dumps(result, indent=4))
