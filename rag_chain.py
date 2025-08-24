from langchain.chains import RetrievalQA
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

# Load embeddings & DB
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = Chroma(persist_directory="./Vector_DB", embedding_function=embedding_model)
retriever = db.as_retriever(search_kwargs={"k": 5})

# Load Ollama model
llm = ChatOllama(model="llama3.2:3b", temperature=0.7)

# Create QA chain (generic)
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True
)

print("✅ General Travel QA Chain is ready!")
