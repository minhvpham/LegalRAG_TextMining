from __future__ import annotations

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from pipeline2.tokenization import simple_tokenize


class BM25Retriever:
    def __init__(self, law_df: pd.DataFrame) -> None:
        self.law_df = law_df
        tokenized_corpus = [simple_tokenize(text) for text in law_df["text"].tolist()]
        self.index = BM25Okapi(tokenized_corpus)

    def search(self, query: str, top_k: int = 20) -> list[int]:
        scores = self.index.get_scores(simple_tokenize(query))
        return np.argsort(scores)[::-1][:top_k].tolist()
