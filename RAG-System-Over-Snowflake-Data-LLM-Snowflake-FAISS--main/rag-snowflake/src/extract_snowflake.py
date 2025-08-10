import os 
import snowflake.connector
import pandas as pd

conn= snowflake.connector.connect(
    user=os.environ["SNOWFLAKE_USER"],
    password=os.environ["SNOWFLAKE_PASSWORD"],
    account=os.environ["SNOWFLAKE_ACCOUNT"],
    warehouse=os.environ.get("SNOWFLAKE_WAREHOUSE"),
    database="RAG_DB",
    schema="RAW"
)

query = "SELECT NAME, DESCRIPTION FROM PRODUCTS;"
df = pd.read_sql(query , conn)
conn.close()

df['text'] = df['NAME'].fillna("")+"\n\n"+df['DESCRIPTION'].fillna("")
df.to_parquet("raw_products.parquet", index=False)
print("Saved raw data to raw_products.parquet")