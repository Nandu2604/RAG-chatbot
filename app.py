# app.py
import streamlit as st
from backend.agents.ingestion_agent import IngestionAgent
from backend.agents.retrieval_agent import RetrievalAgent
from backend.agents.llm_agent import LLMResponseAgent
import time
import uuid

st.set_page_config(page_title="Agentic RAG Chatbot", layout="wide")

st.title("Agentic RAG Chatbot (HF embeddings + FAISS + Streamlit)")

if "retrieval_agent" not in st.session_state:
    st.session_state["retrieval_agent"] = RetrievalAgent()
if "llm_agent" not in st.session_state:
    st.session_state["llm_agent"] = LLMResponseAgent()
if "ingestor" not in st.session_state:
    st.session_state["ingestor"] = IngestionAgent()
if "history" not in st.session_state:
    st.session_state["history"] = []  # list of (user, assistant)

with st.sidebar:
    st.header("Ingest documents")
    uploaded_files = st.file_uploader("Upload documents (PDF, PPTX, DOCX, CSV, TXT/MD)", accept_multiple_files=True, type=['pdf','pptx','docx','csv','txt','md'])
    ingest_btn = st.button("Ingest uploaded files")
    if ingest_btn:
        if not uploaded_files:
            st.warning("Please upload at least one file.")
        else:
            with st.spinner("Parsing & indexing..."):
                chunks = st.session_state["ingestor"].ingest_files(uploaded_files)
                st.session_state["retrieval_agent"].add_chunks(chunks)
                st.session_state["retrieval_agent"].save()
            st.success(f"Ingested {len(chunks)} chunks from {len(uploaded_files)} files.")

    st.markdown("---")
    if st.button("Clear index (WARNING)"):
        # dangerous: only for dev
        st.session_state["retrieval_agent"] = RetrievalAgent()
        st.success("Index cleared in-session.")

st.header("Chat")
query = st.text_input("Ask a question about the uploaded documents", key="query_input")
top_k = st.slider("Top-k retrieval", 1, 10, 4)

if st.button("Ask"):
    if not query:
        st.warning("Enter a question.")
    else:
        trace_id = str(uuid.uuid4())[:8]
        # Coordinator -> RetrievalAgent via MCP-like call
        retrieved = st.session_state["retrieval_agent"].search(query, top_k=top_k)
        # build MCP message for LLMResponseAgent
        mcp_msg = {
            "sender": "RetrievalAgent",
            "receiver": "LLMResponseAgent",
            "type": "RETRIEVAL_RESULT",
            "trace_id": trace_id,
            "payload": {
                "query": query,
                "top_chunks": retrieved
            }
        }
        # LLMAgent produces final answer
        contexts = [ {"text": c["text"], "source": c["source"], "page": c.get("page"), "score": c["score"]} for c in retrieved ]
        with st.spinner("Generating answer..."):
            answer = st.session_state["llm_agent"].generate(query, contexts)
        # store history
        st.session_state["history"].append({"user": query, "assistant": answer, "trace_id": trace_id, "sources": contexts})
        st.rerun()

# display chat
for item in reversed(st.session_state["history"]):
    st.markdown(f"**You:** {item['user']}")
    st.markdown(f"**Assistant:** {item['assistant']}")
    with st.expander("Sources (click to expand)"):
        for i, s in enumerate(item["sources"], 1):
            st.write(f"[{i}] Source: {s.get('source')} (page: {s.get('page')}), score: {s.get('score'):.3f}")
            st.write(s.get("text")[:1000] + ("..." if len(s.get("text"))>1000 else ""))
    st.write("---")
