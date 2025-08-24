# Updated imports
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.prompts import PromptTemplate

ap_prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful travel assistant for Andhra Pradesh tourism.
Use the following context to answer the question.
If you don't know the answer, say you don't know.

Context: {context}
Question: {question}
Answer:"""
)

# --- Embeddings + Vector DB ---
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = Chroma(persist_directory="./Vectors_ap_DB", embedding_function=embedding_model)
retriever = db.as_retriever(search_kwargs={"k": 5})

# --- Ollama LLM ---
llm = Ollama(model="llama2:7b", temperature=0.7)

# --- RAG Chain with Andhra restriction ---
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True,
    chain_type_kwargs={"prompt": ap_prompt}
)

print("✅ Andhra Pradesh Travel RAG chain is ready!")
