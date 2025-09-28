# backend/agents/llm_agent.py
import os
from typing import List, Dict

# Try OpenAI if API key present; otherwise fall back to HF flan-t5-small
OPENAI_KEY = os.environ.get("OPENAI_API_KEY", None)

class LLMResponseAgent:
    def __init__(self, hf_model="google/flan-t5-small"):
        self.use_openai = bool(OPENAI_KEY)
        if self.use_openai:
            import openai
            openai.api_key = OPENAI_KEY
            self.openai = openai
        else:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.tokenizer = AutoTokenizer.from_pretrained(hf_model)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(hf_model).to(self.device)

    def build_prompt(self, query: str, contexts: List[Dict]):
        prompt = "You are a helpful assistant. Use the CONTEXT below to answer the question. If the context does not contain an answer, say you don't know and offer to search the docs.\n\n"
        prompt += "CONTEXT:\n"
        for i, c in enumerate(contexts, 1):
            prompt += f"[{i}] (source: {c.get('source')}, page: {c.get('page')})\n{c.get('text')}\n\n"
        prompt += f"QUESTION: {query}\n\nProvide a concise answer and cite sources as [1], [2] where appropriate.\n\nAnswer:"
        return prompt

    def generate(self, query: str, contexts: List[Dict], max_length=256):
        prompt = self.build_prompt(query, contexts)
        if self.use_openai:
            resp = self.openai.ChatCompletion.create(
                model="gpt-4o-mini" if False else "gpt-3.5-turbo",
                messages=[{"role":"system","content":"You are a helpful assistant."},
                          {"role":"user","content": prompt}],
                temperature=0.0,
                max_tokens=400,
            )
            return resp["choices"][0]["message"]["content"]
        else:
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(self.device)
            outputs = self.model.generate(**inputs, max_length=max_length, num_beams=2)
            answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            return answer
