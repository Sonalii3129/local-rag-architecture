"""Streamlit front end. Run with: streamlit run app.py"""

import streamlit as st

from rag.config import build_pipeline
from rag.ollama import OllamaError

st.set_page_config(page_title="Local RAG", layout="centered")
st.title("Ask the documents")

pipeline = st.cache_resource(build_pipeline)()
question = st.text_input("Question", placeholder="How long are rejected files kept?")

if question.strip():
    try:
        answer = pipeline.ask(question)
    except OllamaError:
        st.error("Ollama isn't reachable. Start it with `ollama serve`, then try again.")
        st.stop()
    if answer.refused:
        st.warning(answer.text)
    else:
        st.write(answer.text)
        for n, chunk in enumerate(answer.citations, start=1):
            with st.expander(f"[{n}] {chunk.section} ({chunk.source})"):
                st.write(chunk.text)
