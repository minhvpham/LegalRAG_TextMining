from __future__ import annotations

import numpy as np
import pandas as pd


class DenseRetriever:
    def __init__(
        self,
        law_df: pd.DataFrame,
        model_name: str,
        device: str = "auto",
        batch_size: int = 16,
        max_seq_length: int = 2048,
        use_fp16: bool = True,
        use_faiss_gpu: bool = False,
    ) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        self.law_df = law_df
        self.device = _resolve_device(device)
        model_kwargs = {"torch_dtype": torch.float16} if use_fp16 and self.device == "cuda" else {}
        self.encoder = SentenceTransformer(model_name, device=self.device, model_kwargs=model_kwargs)
        self.encoder.max_seq_length = max_seq_length
        self.embeddings = self.encoder.encode(
            law_df["text"].tolist(),
            convert_to_numpy=True,
            normalize_embeddings=True,
            batch_size=batch_size,
            show_progress_bar=True,
        ).astype("float32")
        self.index = _build_faiss_index(self.embeddings, use_faiss_gpu and self.device == "cuda")

    def search(self, query: str, top_k: int = 20) -> list[int]:
        query_emb = self.encoder.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
        if self.index is not None:
            _, indices = self.index.search(query_emb, top_k)
            return indices[0].tolist()

        scores = np.dot(self.embeddings, query_emb.T).reshape(-1)
        return np.argsort(scores)[::-1][:top_k].tolist()

    def search_within_laws(self, query: str, law_ids: list[str], top_k: int = 20) -> list[int]:
        if not law_ids:
            return []
        valid_indices = self.law_df.index[self.law_df["law_id"].isin(law_ids)].tolist()
        if not valid_indices:
            return []

        query_emb = self.encoder.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
        scores = np.dot(self.embeddings[valid_indices], query_emb.T).reshape(-1)
        local_ranks = np.argsort(scores)[::-1][:top_k]
        return [valid_indices[i] for i in local_ranks]


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _build_faiss_index(embeddings: np.ndarray, use_gpu: bool):
    try:
        import faiss
    except ImportError:
        return None

    index = faiss.IndexFlatIP(embeddings.shape[1])
    if use_gpu and hasattr(faiss, "index_cpu_to_all_gpus"):
        index = faiss.index_cpu_to_all_gpus(index)
    index.add(embeddings)
    return index
