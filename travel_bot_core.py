from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

# --- System Instructions ---
SYSTEM = """
You are a polite and friendly Travel AI Assistant.
- Greet the user warmly.
- Ask clarifying questions naturally (like ChatGPT, not like a form).
- Collect details: name, destination, origin, duration, interests.
- Use past conversation context so you don’t repeat questions.
- Once you have enough details, create a personalized travel plan.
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
