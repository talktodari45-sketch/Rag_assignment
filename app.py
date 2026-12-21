import streamlit as st
from src.rag_assignment.agent import chat_with_agent

st.title("ShopEasy Customer Support")

if "session_id" not in st.session_state:
    st.session_state.session_id = "ui_session_1"
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

if prompt := st.chat_input("Ask about orders, returns, shipping, or warranty..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)
    res = chat_with_agent(st.session_state.session_id, prompt)
    st.session_state.messages.append({"role": "assistant", "content": res["response"]})
    st.chat_message("assistant").write(res["response"])
    with st.expander("Debug: Tools & Documents Used"):
        st.write("Tools:", res["tools_used"])
        st.write("Documents:", res["documents_used"])