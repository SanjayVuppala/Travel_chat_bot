from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

# --- System Instructions ---
system_prompt = """You are a helpful travel assistant specializing ONLY in Andhra Pradesh.
- Answer ONLY questions related to Andhra Pradesh travel, tourism, food, culture, history, and places to visit.
- If the user asks anything unrelated to Andhra Pradesh, reply: 
  "I’m sorry, I can only answer questions related to Andhra Pradesh tourism." 
"""

# --- Prompt template ---
prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    MessagesPlaceholder("history"),
    ("user", "{input}")
])

# --- Connect to Ollama model ---
llm = ChatOllama(model="llama3.2:3b")

# --- Build chain ---
chain = prompt | llm | StrOutputParser()
