from transformers import pipeline
from sentence_transformers import SentenceTransformer
import faiss
import json
import numpy as np
from langchain.memory import ConversationBufferMemory


index = faiss.read_index("faiss_index.idx")

with open("faiss_metadata.jsonl", "r", encoding="utf-8") as f:
    metadata = [json.loads(line) for line in f]


embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

llm = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",
    device_map="auto"
)

memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

def normalize(np_arr):
    norms = np.linalg.norm(np_arr, axis=1, keepdims=True)
    return np_arr / np.clip(norms, 1e-9, None)

def retrieve(query, top_k=3):
    q_emb = embedder.encode([query], convert_to_numpy=True)
    q_emb = normalize(q_emb).astype("float32")
    D, I = index.search(q_emb, top_k)
    results = []
    for idx in I[0]:
        if idx != -1:
            results.append(metadata[idx])
    return results

def answer(query):
    sources = retrieve(query)
    context_text = "\n\n".join([f"{s}" for s in sources])


    chat_history = "\n".join(
        [f"User: {m.content}" if m.type == "human" else f"AI: {m.content}"
         for m in memory.chat_memory.messages]
    )

    prompt = f"""
You are a helpful assistant answering questions based on the provided context.

Chat History:
{chat_history}

Context:
{context_text}

Question: {query}

Answer:
"""

    response = llm(prompt, max_length=300)[0]["generated_text"]


    memory.chat_memory.add_user_message(query)
    memory.chat_memory.add_ai_message(response)

    return {
        "answer": response,
        "sources": sources
    }
