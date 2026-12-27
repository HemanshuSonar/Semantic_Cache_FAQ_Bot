import json
from pathlib import Path

LOG_PATH = Path(__file__).resolve().parent.parent / "data" / "requests.jsonl"


def log_request(question, status, similarity, latency_ms, tokens_used):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "question": question,
        "status": status,
        "similarity": similarity,
        "latency_ms": latency_ms,
        "tokens_used": tokens_used
    }

    with LOG_PATH.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")