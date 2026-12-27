import numpy as np
from embeddings import generate_embedding


def calculate_similarity(question1, question2):
    vector1 = generate_embedding(question1)
    vector2 = generate_embedding(question2)
    similarity = np.dot(vector1, vector2)
    return float(similarity)


if __name__ == "__main__":
    pairs = [
        ("How long does a refund take?", "Refund kab tak aayega?"),
        ("How long does a refund take?", "How do I reset my password?"),
        ("How can I track my order?", "Mera order kahan hai?"),
    ]

    for question1, question2 in pairs:
        print(f"{question1} | {question2}: {calculate_similarity(question1, question2):.4f}")
