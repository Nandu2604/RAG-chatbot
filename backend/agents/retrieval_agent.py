# backend/agents/retrieval_agent.py
import os, json, numpy as np
from sentence_transformers import SentenceTransformer
import faiss

class RetrievalAgent:
    def __init__(self, model_name="all-MiniLM-L6-v2", index_path="faiss.index", meta_path="metadata.json"):
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.index_path = index_path
        self.meta_path = meta_path
        # use inner product on normalized vectors -> equivalent to cosine
        quant = faiss.IndexFlatIP(self.dim)
        self.index = faiss.IndexIDMap(quant)
        self.metadata = {}   # maps int_id -> metadata dict
        self._next_int_id = 1
        # load if exists
        if os.path.exists(index_path) and os.path.exists(meta_path):
            try:
                self.index = faiss.read_index(index_path)
                with open(meta_path, "r", encoding="utf-8") as f:
                    self.metadata = json.load(f)
                # set next id
                used_ids = [int(k) for k in self.metadata.keys()]
                if used_ids:
                    self._next_int_id = max(used_ids) + 1
            except Exception as e:
                print("Failed to load existing index:", e)

    def _embed_texts(self, texts):
        embs = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        # normalize
        norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-10
        embs = embs / norms
        return embs.astype('float32')

    def add_chunks(self, chunks: list):
        texts = [c["text"] for c in chunks]
        embs = self._embed_texts(texts)
        ids = np.arange(self._next_int_id, self._next_int_id + len(texts)).astype('int64')
        self.index.add_with_ids(embs, ids)
        for i, c in enumerate(chunks):
            int_id = int(ids[i])
            self.metadata[int_id] = {
                "uid": c["uid"],
                "source": c["source"],
                "page": c["page"],
                "text": c["text"]
            }
        self._next_int_id += len(texts)

    def search(self, query: str, top_k: int = 5):
        q_emb = self._embed_texts([query])
        D, I = self.index.search(q_emb, top_k)
        results = []
        for score, int_id in zip(D[0], I[0]):
            if int_id == -1:
                continue
            md = self.metadata.get(int(int_id), {})
            md = dict(md)  # copy
            md["score"] = float(score)
            md["int_id"] = int(int_id)
            results.append(md)
        return results

    def save(self):
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)
