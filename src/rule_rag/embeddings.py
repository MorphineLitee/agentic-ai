from __future__ import annotations

from typing import Protocol


class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAIEmbedder:
    BATCH = 96

    def __init__(self, api_key: str, model: str):
        if not api_key or len(api_key) < 10:
            raise RuntimeError("OPENAI_API_KEY is missing or looks like a placeholder. "
                               "Set a real key in .env.")
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.BATCH):
            resp = self.client.embeddings.create(model=self.model, input=texts[i:i + self.BATCH])
            out.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
        return out
