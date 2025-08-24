import streamlit as st
from travel_bot_core import chain
from memory import get_memory
from RAG_Data.rag_chain import qa_chain

# --- Streamlit UI setup ---
st.title("✈️ Travel AI Assistant 🏖️🌴🧳")
st.set_page_config(page_title="Travel AI Assistant", page_icon="✈️")

# --- Session state for chat history ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "history" not in st.session_state:
    st.session_state.history = get_memory()  # reuse the same memory module

if len(st.session_state.messages) == 0:
    greeting = "Hi! How can I help you today?"
    st.session_state.messages.append({"role": "assistant", "content": greeting})

# --- Display chat history ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- Chat input ---
if user_input := st.chat_input("Type your message..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.chat_message("user").markdown(user_input)

    # Generate response
    response = chain.invoke({
        "history": st.session_state.history,
        "input": user_input
    })

    # Add bot response
    st.session_state.messages.append({"role": "assistant", "content": response})
    st.chat_message("assistant").markdown(response)

    # Update history
    st.session_state.history.append(("user", user_input))
    st.session_state.history.append(("assistant", response))
