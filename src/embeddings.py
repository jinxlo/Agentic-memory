from __future__ import annotations

from typing import List

import requests
from fastembed import TextEmbedding


_FASTEMBED_MODELS: dict[str, TextEmbedding] = {}


class EmbeddingClient:
    def __init__(self, provider: str, fastembed_model: str, ollama_base_url: str, ollama_model: str) -> None:
        self.provider = provider
        self.fastembed_model = fastembed_model
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.ollama_model = ollama_model

    def embed(self, text: str) -> List[float]:
        if self.provider == "fastembed":
            model = _FASTEMBED_MODELS.get(self.fastembed_model)
            if model is None:
                model = TextEmbedding(model_name=self.fastembed_model)
                _FASTEMBED_MODELS[self.fastembed_model] = model
            vector = next(model.embed([text]))
            return [float(x) for x in vector]

        if self.provider != "ollama":
            raise ValueError(f"unsupported embedding provider: {self.provider}")

        resp = requests.post(
            f"{self.ollama_base_url}/api/embeddings",
            json={"model": self.ollama_model, "prompt": text},
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        vector = data.get("embedding")
        if not isinstance(vector, list):
            raise RuntimeError("invalid embedding response from Ollama")
        return [float(x) for x in vector]
