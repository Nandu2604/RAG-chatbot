# backend/agents/ingestion_agent.py
import io, uuid
from typing import List, Dict
from pathlib import Path
from backend.utils.text_utils import char_chunk_text

# file parsers
import pdfplumber
from pptx import Presentation
import docx
import pandas as pd

class IngestionAgent:
    def __init__(self, chunk_size=500, overlap=100):
        self.chunk_size = chunk_size
        self.overlap = overlap

    # parse helpers return list of (page_index, text)
    def parse_pdf(self, file_bytes_or_path):
        pages = []
        if isinstance(file_bytes_or_path, (bytes, bytearray)):
            f = io.BytesIO(file_bytes_or_path)
        else:
            f = file_bytes_or_path
        with pdfplumber.open(f) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                pages.append((i+1, text))
        return pages

    def parse_pptx(self, file_bytes_or_path):
        prs = Presentation(io.BytesIO(file_bytes_or_path) if isinstance(file_bytes_or_path, (bytes,bytearray)) else file_bytes_or_path)
        slides = []
        for i, slide in enumerate(prs.slides):
            texts = []
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    texts.append(shape.text)
            slides.append((i+1, "\n".join(texts)))
        return slides

    def parse_docx(self, file_bytes_or_path):
        doc = docx.Document(io.BytesIO(file_bytes_or_path) if isinstance(file_bytes_or_path, (bytes,bytearray)) else file_bytes_or_path)
        paras = [p.text for p in doc.paragraphs]
        return [(1, "\n".join(paras))]

    def parse_csv(self, file_bytes_or_path):
        df = pd.read_csv(io.BytesIO(file_bytes_or_path) if isinstance(file_bytes_or_path, (bytes,bytearray)) else file_bytes_or_path)
        texts = df.astype(str).apply(lambda r: " | ".join(r.values.tolist()), axis=1).tolist()
        return [(i+1, t) for i,t in enumerate(texts)]

    def parse_txt(self, file_bytes_or_path):
        if isinstance(file_bytes_or_path, (bytes, bytearray)):
            text = file_bytes_or_path.decode("utf-8", errors="ignore")
        else:
            with open(file_bytes_or_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        return [(1, text)]

    def ingest_files(self, uploaded_files) -> List[Dict]:
        """
        uploaded_files: list of streamlit UploadedFile objects OR list of file-path strings.
        Returns list of chunks, each chunk is a dict with id,text,source,page,start,end
        """
        chunks = []
        for f in uploaded_files:
            # support both streamlit UploadedFile and local path
            if hasattr(f, "getvalue"):
                name = f.name
                data = f.getvalue()
                path_like = None
            else:
                name = Path(f).name
                data = None
                path_like = f

            ext = Path(name).suffix.lower()
            pages = []
            try:
                if ext == ".pdf":
                    pages = self.parse_pdf(data if data else path_like)
                elif ext == ".ppt" or ext == ".pptx":
                    pages = self.parse_pptx(data if data else path_like)
                elif ext == ".docx":
                    pages = self.parse_docx(data if data else path_like)
                elif ext == ".csv":
                    pages = self.parse_csv(data if data else path_like)
                elif ext in [".md", ".txt"]:
                    pages = self.parse_txt(data if data else path_like)
                else:
                    # fallback: try text
                    pages = self.parse_txt(data if data else path_like)
            except Exception as e:
                # skip problematic files but log minimal info
                print(f"[IngestionAgent] Failed to parse {name}: {e}")
                continue

            for page_idx, text in pages:
                for start, end, chunk_text in char_chunk_text(text, self.chunk_size, self.overlap):
                    chunk = {
                        "uid": str(uuid.uuid4()),
                        "text": chunk_text,
                        "source": name,
                        "page": page_idx,
                        "start": start,
                        "end": end,
                    }
                    chunks.append(chunk)
        return chunks
