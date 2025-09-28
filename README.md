\# RAG Chatbot (Work in Progress)



This repo contains my implementation of a \*\*Retrieval-Augmented Generation (RAG) Chatbot\*\* using \*\*HuggingFace embeddings\*\*, \*\*FAISS vector store\*\*, and a \*\*Streamlit UI\*\*.



So far, I have:



\* Created the project folder and virtual environment.

\* Installed dependencies (`streamlit`, `faiss-cpu`, `sentence-transformers`, `transformers`, `torch`, etc.).

\* Built the folder structure (`backend/agents`, `backend/utils`).

\* Implemented:



&nbsp; \* \*\*IngestionAgent\*\* → parses PDF, PPTX, DOCX, CSV, TXT/MD and chunks text.

&nbsp; \* \*\*RetrievalAgent\*\* → stores embeddings in FAISS, retrieves top chunks.

&nbsp; \* \*\*LLMResponseAgent\*\* → builds prompts and uses HuggingFace FLAN-T5 or OpenAI API (if available).

&nbsp; \* \*\*text\_utils\*\* → helper for text chunking.

&nbsp; \* \*\*Streamlit app\*\* (`app.py`) → UI for uploading files, ingestion, asking questions, and displaying answers with sources.

\* Fixed Streamlit API update (`st.experimental\_rerun` → `st.rerun`).

\* Successfully ran the chatbot and downloaded HuggingFace models (`all-MiniLM-L6-v2`, `flan-t5-small`).



---



\##  Current Project Structure



```

rag-chatbot/

├─ backend/

│  ├─ agents/

│  │  ├─ ingestion\_agent.py

│  │  ├─ retrieval\_agent.py

│  │  └─ llm\_agent.py

│  └─ utils/

│     └─ text\_utils.py

├─ app.py

├─ requirements.txt

└─ README.md

```



---



\##  Setup Steps Completed



\### 1. Create project \& virtual environment



```powershell

mkdir rag-chatbot

cd rag-chatbot

py -m venv .venv

.\\.venv\\Scripts\\Activate.ps1

```



(Allowed PowerShell scripts with `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.)



\### 2. Install dependencies



```powershell

pip install -r requirements.txt

```



\### 3. Run Streamlit app



```powershell

streamlit run app.py

```



---



\##  Current Features Working



\* Upload documents and ingest them.

\* Store chunks in FAISS index with embeddings.

\* Retrieve top-k relevant chunks.

\* Generate answers with HuggingFace FLAN-T5.

\* Streamlit UI for multi-turn Q\&A.

\* Display retrieved sources with each answer.



---





