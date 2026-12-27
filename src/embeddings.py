from sentence_transformers import SentenceTransformer

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")


def generate_embedding(question):
    return model.encode(question, normalize_embeddings=True)


if __name__ == "__main__":
    questions = [
        "How long does a refund take?",
        "Refund kab tak aayega?",
        "How do I reset my password?",
    ]
    for question in questions:
        print(f"{question} -> {generate_embedding(question).shape}")
