import argparse
import numpy as np
from sentence_transformers import SentenceTransformer
import requests


def read_document(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def split_text(text, chunk_size=40, overlap=10):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunks.append(" ".join(words[i:i + chunk_size]))
        i += chunk_size - overlap
    return chunks


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def retrieve(query, chunks, embeddings, model, top_k=3):
    query_emb = model.encode([query])[0]
    scores = sorted(
        [(cosine_similarity(query_emb, emb), i) for i, emb in enumerate(embeddings)],
        reverse=True
    )
    return [chunks[i] for _, i in scores[:top_k]]


def generate_answer(question, context_chunks):
    context = "\n\n".join(f"[Фрагмент {i+1}]: {ch}" for i, ch in enumerate(context_chunks))

    prompt = f"""Ты помощник, который отвечает на вопросы СТРОГО на основе предоставленных фрагментов документа.
    Если ответа в фрагментах нет - напиши "В документе нет ответа на этот вопрос."
    Не используй знания из других источников.

    {context}

    Вопрос: {question}
    Ответ:"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": "llama3.2", "prompt": prompt, "stream": False}
    )
    return response.json()["response"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--document", required=True)
    parser.add_argument("--question", required=True)
    args = parser.parse_args()

    text = read_document(args.document)
    chunks = split_text(text)

    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = embedder.encode(chunks)

    top_chunks = retrieve(args.question, chunks, embeddings, embedder)
    answer = generate_answer(args.question, top_chunks)

    print(f"\nВопрос:\n{args.question}")
    print(f"\nОтвет:\n{answer}")
    print("\nИсточники:")
    for i, ch in enumerate(top_chunks, 1):
        print(f"{i}) {ch[:300]}\n")


if __name__ == "__main__":
    main()