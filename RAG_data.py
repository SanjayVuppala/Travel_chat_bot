import pandas as pd
from langchain.docstore.document import Document
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# 1. Load dataset
df = pd.read_csv("./cleaned_places.csv")
df = df.dropna(subset=["Place_desc"])

# 2. Convert to Documents
documents = [
    Document(
        page_content=row["Place_desc"],
        metadata={
            "city": row["City"],
            "place": row["Place"],
            "rating": row["Ratings"],
            "distance": row["Distance_km"]
        }
    )
    for _, row in df.iterrows()
]

# 3. Embeddings
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 4. Create & persist Chroma DB
db = Chroma.from_documents(
    documents=documents,
    embedding=embedding_model,
    persist_directory="./Vector_DB"
)
db.persist()

print("✅ Vector DB built and saved!")
