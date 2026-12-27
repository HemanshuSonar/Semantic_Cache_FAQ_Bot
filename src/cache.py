import json
from pathlib import Path
from datetime import datetime, timedelta, timezone

import faiss
import numpy as np
from embeddings import generate_embedding

import re

FAQ_PATH = Path(__file__).resolve().parent.parent / "data" / "faq.json"

NEGATION_WORDS = {"not", "no", "never", "nahi", "mat"}
CACHE_TTL_DAYS = 7

index = None
faqs = []
cache_timestamps = []


def contains_order_id(text):
    pattern = r"(?:#\d+|ORD-\d+|\border\s+\d+\b)"

    return bool(re.search(pattern, text, re.IGNORECASE))

def contains_email(text):
    pattern = r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"
    return bool(re.search(pattern, text))

def contains_personal_data(text):
    return (
        contains_order_id(text)
        or contains_email(text)
        or contains_name(text)
    )

def contains_name(text):
    pattern = r"\b(?:my name is|i am)\s+([a-z]+)(?:\s+([a-z]+))?\b"

    match = re.search(pattern, text, re.IGNORECASE)

    if not match:
        return False

    non_name_words = {
        "waiting", "looking", "trying", "checking",
        "asking", "having", "going", "not", "unable"
    }

    first_word = match.group(1).lower()

    return first_word not in non_name_words


def has_negation(text):
    text = text.lower()

    # Handle contractions
    text = re.sub(r"\bdon['’]t\b", "do not", text)
    text = re.sub(r"\bcan['’]t\b", "can not", text)
    text = re.sub(r"\bwon['’]t\b", "will not", text)

    # Extract words without punctuation
    words = re.findall(r"\b[a-z]+\b", text)

    return any(word in NEGATION_WORDS for word in words)


def is_expired(created_at):
    now = datetime.now(timezone.utc)
    expiry_time = created_at + timedelta(days=CACHE_TTL_DAYS)

    return now >= expiry_time


def load_faqs():
    with FAQ_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)

    items = data["faqs"] if isinstance(data, dict) else data

    if not items:
        raise ValueError("No FAQs found")

    return items


def build_cache():
    global index, faqs, cache_timestamps

    faqs = load_faqs()

    vectors = np.asarray(
        [generate_embedding(faq["question"]) for faq in faqs],
        dtype=np.float32
    )

    index = faiss.IndexFlatIP(384)
    index.add(vectors)

    # Assign one UTC timestamp per FAQ
    now = datetime.now(timezone.utc)

    cache_timestamps = [now for _ in faqs]

    return index

def search_cache(question):
    global index

    # Privacy guard: Check before FAISS
    if contains_personal_data(question):
        print("PRIVACY GUARD: User-specific data detected")
        print("Skipping semantic cache")

        return None, -1.0

    if index is None:
        index = build_cache()

    query_vector = np.asarray(
        generate_embedding(question),
        dtype=np.float32
    ).reshape(1, 384)

    scores, indices = index.search(query_vector, 1)

    position = int(indices[0][0])

    faq = faqs[position]
    similarity = float(scores[0][0])

    # Negation guard
    if has_negation(question) != has_negation(faq["question"]):
        print("NEGATION GUARD: Cache match rejected")
        return faq, -1.0

    # TTL guard
    created_at = cache_timestamps[position]

    if is_expired(created_at):
        print("TTL GUARD: Cache entry expired")
        print("Matched FAQ:", faq["question"])
        print("Cache age:", datetime.now(timezone.utc) - created_at)

        return faq, -1.0

    return faq, similarity

if __name__ == "__main__":
    questions = [
        "My name is Rahul Sharma",
        "My email is rahul@gmail.com",
        "Where is my order #12345?",
        "What is your return policy?",
        "I am waiting for my refund"
    ]

    for question in questions:
        if contains_personal_data(question):
            print(question, "-> PRIVACY BYPASS")
        else:
            print(question, "-> NORMAL CACHE LOOKUP")