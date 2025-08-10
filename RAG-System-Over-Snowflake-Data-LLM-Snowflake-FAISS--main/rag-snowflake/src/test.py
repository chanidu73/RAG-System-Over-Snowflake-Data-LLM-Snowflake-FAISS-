# import pandas as pd

# df = pd.read_parquet("raw_products.parquet")
# print(df.head())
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


# for _, row in df.iterrows():
#     chunks = splitter.split_text(row['text'])
#     for i ,ch in enumerate(chunks):
#         docs.append(ch)
#         metadatas.append({
#             "source_table": "DESCRIPTION",
#             "chunk_index": i
#         })

j =1
for _, row in df.iterrows():
    chunks = splitter.split_text(row["text"])
    for ch in chunks:
        print(ch)
        # print(j)
        # j = j +1
# for meta in metadatas:
#     print(meta)