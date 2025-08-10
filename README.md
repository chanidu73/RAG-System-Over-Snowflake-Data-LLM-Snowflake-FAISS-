# RAG System Over Snowflake Data (LLM + Snowflake + FAISS)

This project demonstrates **Retrieval-Augmented Generation (RAG)** over structured data stored in **Snowflake**.  
It extracts product descriptions from Snowflake, chunks them, embeds using **Sentence Transformers**, stores embeddings in **FAISS**, and queries them with an **open-source LLM** via **LangChain**.

---

## 🚀 Features
- **Data Source**: Snowflake-hosted product data
- **Chunking & Embedding**: Sentence Transformers (`all-MiniLM-L6-v2`)
- **Vector Store**: FAISS for fast similarity search
- **LLM Integration**: Open-source models from Hugging Face
- **Deployment**: Streamlit-based UI for interactive querying

---

## 📂 Project Structure

rag-snowflake/
│
├── data/
│ └── raw_products.parquet # Exported product data from Snowflake
│
├── src/
│ ├── build_faiss_index.py # Extract, chunk, embed, and store in FAISS
│ ├── query_rag.py # Query pipeline with LangChain + FAISS
│ ├── utils_snowflake.py # Snowflake connection & query helpers
│ └── app.py # Streamlit UI
│
├── requirements.txt # Python dependencies
├── README.md # Project documentation
└── faiss_metadata.jsonl # Metadata for FAISS index

yaml
Copy
Edit

---

## 🛠️ Setup

### 1️⃣ Clone Repository
```bash
git clone https://github.com/chanidu73/RAG-System-Over-Snowflake-Data-LLM-Snowflake-FAISS-.git
cd rag-snowflake
2️⃣ Install Dependencies
bash
Copy
Edit
pip install -r requirements.txt
3️⃣ Configure Snowflake
Create a .env file in the project root:

env
Copy
Edit
SNOWFLAKE_USER=your_username
SNOWFLAKE_PASSWORD=your_password
SNOWFLAKE_ACCOUNT=your_account
SNOWFLAKE_DATABASE=your_database
SNOWFLAKE_SCHEMA=PUBLIC
SNOWFLAKE_WAREHOUSE=your_warehouse
📦 Load Data into Snowflake
Run this SQL to insert 200+ random products:

sql
Copy
Edit
INSERT INTO PRODUCTS (NAME, DESCRIPTION)
SELECT
    CONCAT(name_list[uniform(1, 20, random())], ' Model ', uniform(100, 999, random())) AS NAME,
    desc_list[uniform(1, 10, random())] AS DESCRIPTION
FROM TABLE(GENERATOR(ROWCOUNT => 200)),
LATERAL (
    SELECT 
        ARRAY_CONSTRUCT(
            'Wireless Mouse', 'Mechanical Keyboard', 'Noise Cancelling Headphones', '4K Monitor',
            'USB-C Hub', 'Gaming Chair', 'Portable SSD', 'Smartphone Stand', 'Bluetooth Speaker',
            'LED Desk Lamp', 'External Hard Drive', 'Fitness Tracker', 'Smartwatch', 'Tablet Case',
            'Webcam', 'Ergonomic Office Chair', 'HD Projector', 'Graphic Tablet', 'Wi-Fi Router',
            'VR Headset'
        ) AS name_list,
        ARRAY_CONSTRUCT(
            'High quality and durable.',
            'Lightweight and portable.',
            'Ergonomic design for comfort.',
            'Compatible with multiple devices.',
            'Energy efficient and long-lasting.',
            'Premium materials and finish.',
            'High performance and reliable.',
            'Compact design for small spaces.',
            'Eco-friendly and safe.',
            'Affordable with great value.'
        ) AS desc_list
) lists;
🏗️ Build FAISS Index
bash
Copy
Edit
python src/build_faiss_index.py
This will:

Fetch data from Snowflake

Chunk text into manageable pieces

Create embeddings using sentence-transformers/all-MiniLM-L6-v2

Store them in a FAISS index

🔍 Query with RAG
bash
Copy
Edit
python src/query_rag.py
Or run the Streamlit app:

bash
Copy
Edit
streamlit run src/app.py
🧠 Architecture Overview
scss
Copy
Edit
Snowflake (Structured Data)
        ↓
    Data Extract
        ↓
  Text Chunking (LangChain)
        ↓
 Sentence Embeddings (MiniLM)
        ↓
  FAISS Vector Store
        ↓
Retriever → LLM (Hugging Face)
        ↓
  Streamlit UI
📚 Tech Stack
Snowflake (Data warehouse)

FAISS (Vector search)

Sentence Transformers (Embedding model)

LangChain (RAG pipeline)

Streamlit (UI)

Python 3.10+
