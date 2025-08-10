import os , json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import pandas as pd
from langchain.text_splitter import RecursiveCharacterTextSplitter

df = pd.read_parquet("raw_products.parquet")

chunk_size = 1000    
chunk_overlap = 200

splitter =RecursiveCharacterTextSplitter(chunk_size=chunk_size , chunk_overlap=chunk_overlap)

docs = []
metadatas =[]

i =1
for _, row in df.iterrows():
    chunks = splitter.split_text(row['text'])
    for ch in chunks:
        docs.append(ch)
        metadatas.append({
            "source_table": ch,
            "chunk_index": i 
        })
        i =i+1

embed_model_name = "sentence-transformers/all-MiniLM-L6-v2"
embedder = SentenceTransformer(embed_model_name)
embs = embedder.encode(docs , convert_to_numpy=True , show_progress_bar=True )



def normalize(np_arr):
    norms = np.linalg.norm(np_arr , axis=1 , keepdims=True)
    return np_arr / np.clip(norms , 1e-9 , None)
embes = normalize(embs).astype("float32")
d = embs.shape[1]
print("test two")
index = faiss.IndexIDMap(faiss.IndexFlatIP(d))
ids = np.arange(len(embs)).astype("int64")
index.add_with_ids(embs , ids)
print("test one")

faiss.write_index(index , 'faiss_index.idx')
with open("faiss_metadata.jsonl", "w", encoding="utf-8") as f:
    for i, m in enumerate(metadatas):
        m_out = {"id": int(i), **m}
        f.write(json.dumps(m_out, ensure_ascii=False) + "\n")

print("Built and saved FAISS index + metadata")
