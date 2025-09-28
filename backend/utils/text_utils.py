# backend/utils/text_utils.py
import re
from typing import List, Tuple

def char_chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> List[Tuple[int,int,str]]:
    """
    Simple character-based chunker returning list of (start, end, chunk_text).
    """
    if not text:
        return []
    text = re.sub(r"\s+", " ", text).strip()
    chunks = []
    start = 0
    L = len(text)
    while start < L:
        end = start + chunk_size
        if end >= L:
            chunk = text[start:L]
            chunks.append((start, L, chunk.strip()))
            break
        # prefer cutting at last space for readability
        sub = text[start:end]
        last_space = sub.rfind(" ")
        if last_space > int(chunk_size * 0.6):
            end = start + last_space
        chunk = text[start:end]
        chunks.append((start, end, chunk.strip()))
        start = max(0, end - overlap)
    return chunks
