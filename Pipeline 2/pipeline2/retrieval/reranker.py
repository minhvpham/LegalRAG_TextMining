from __future__ import annotations

import pandas as pd


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        batch_size: int = 16,
        use_fp16: bool = True,
        trust_remote_code: bool = False,
    ) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        self.batch_size = batch_size
        self.device = _resolve_device(device)
        model_kwargs = {"torch_dtype": torch.float16} if use_fp16 and self.device == "cuda" else {}
        self.model = CrossEncoder(
            model_name,
            device=self.device,
            trust_remote_code=trust_remote_code,
            model_kwargs=model_kwargs,
        )

    def rerank(self, query: str, law_df: pd.DataFrame, doc_indices: list[int], top_k: int = 5) -> list[int]:
        if not doc_indices:
            return []
        pairs = [[query, str(law_df.iloc[doc_id]["text"])] for doc_id in doc_indices]
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        scored = sorted(zip(doc_indices, scores), key=lambda item: item[1], reverse=True)
        return [idx for idx, _ in scored[:top_k]]


def expand_neighboring_articles(
    doc_indices: list[int],
    law_df: pd.DataFrame,
    window_first: int = 1,
    window_others: int = 1,
) -> list[int]:
    if not doc_indices:
        return []

    expanded: list[int] = []
    seen: set[int] = set()

    for idx in doc_indices:
        if idx not in seen:
            expanded.append(idx)
            seen.add(idx)

    for rank, doc_id in enumerate(doc_indices):
        current_law = law_df.iloc[doc_id]["law_id"]
        window = window_first if rank == 0 else window_others
        for step in range(1, window + 1):
            for neighbor_id in (doc_id - step, doc_id + step):
                if 0 <= neighbor_id < len(law_df) and neighbor_id not in seen:
                    if law_df.iloc[neighbor_id]["law_id"] == current_law:
                        expanded.append(neighbor_id)
                        seen.add(neighbor_id)
    return expanded


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"
