"""Train and evaluate BGE CrossEncoder and LambdaMART rerankers.

The two rerankers are deliberately independent: each receives the candidates
created by the same lightweight TF-IDF first-stage retriever, trains its own
model, and writes its own result file.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_CHUNKS_PATH = DATA_DIR / "alqac25_law_chunks.json"
TOKEN_PATTERN = re.compile(r"(?u)\b\w+\b")


def load_json(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return value


def write_json(path: Path, value: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
    return path


def article_key(law_id: Any, article_id: Any) -> tuple[str, str]:
    return str(law_id).strip(), str(article_id).strip()


def chunk_key(chunk: dict[str, Any]) -> tuple[str, str]:
    metadata = chunk.get("metadata", {})
    return article_key(metadata.get("article_id", ""), metadata.get("text_id", ""))


def relevant_keys(question: dict[str, Any]) -> set[tuple[str, str]]:
    return {
        article_key(item.get("law_id", ""), item.get("article_id", ""))
        for item in question.get("relevant_articles", [])
    }


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


class CandidateRetriever:
    """A reproducible first-stage retriever shared by both rerankers."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = chunks
        self.texts = [str(chunk.get("page_content", "")) for chunk in chunks]
        self.vectorizer = TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), min_df=1, sublinear_tf=True
        )
        self.matrix = self.vectorizer.fit_transform(self.texts)

    def retrieve(
        self,
        question: dict[str, Any],
        top_k: int,
        include_relevant: bool = False,
    ) -> list[int]:
        query = str(question.get("text", ""))
        scores = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        top_k = min(max(top_k, 1), len(self.chunks))
        indices = np.argpartition(scores, -top_k)[-top_k:]
        ranked = indices[np.argsort(scores[indices])[::-1]].tolist()

        # Positives must occur in the training groups.  Never use this option
        # for test data, because that would leak the gold labels.
        if include_relevant:
            positive_keys = relevant_keys(question)
            positive_indices = [
                index for index, chunk in enumerate(self.chunks)
                if chunk_key(chunk) in positive_keys
            ]
            ranked = list(dict.fromkeys(positive_indices + ranked))
        return ranked


class LambdaMARTFeatures:
    """Features that do not depend on BGE or its training results."""

    def __init__(self, retriever: CandidateRetriever) -> None:
        self.retriever = retriever
        document_frequencies: Counter[str] = Counter()
        for text in retriever.texts:
            document_frequencies.update(set(tokenize(text)))
        document_count = max(len(retriever.texts), 1)
        self.idf = {
            token: math.log((document_count + 1) / (frequency + 1)) + 1
            for token, frequency in document_frequencies.items()
        }

    def transform(self, query: str, candidate_indices: Iterable[int]) -> np.ndarray:
        indices = list(candidate_indices)
        query_vector = self.retriever.vectorizer.transform([query])
        cosine = (self.retriever.matrix[indices] @ query_vector.T).toarray().ravel()
        query_tokens = tokenize(query)
        query_set = set(query_tokens)
        rows: list[list[float]] = []
        for position, (index, tfidf_score) in enumerate(zip(indices, cosine), start=1):
            document_tokens = tokenize(self.retriever.texts[index])
            document_set = set(document_tokens)
            intersection = query_set & document_set
            union = query_set | document_set
            weighted_overlap = sum(self.idf.get(token, 1.0) for token in intersection)
            weighted_query = sum(self.idf.get(token, 1.0) for token in query_set) or 1.0
            rows.append([
                float(tfidf_score),
                len(intersection) / max(len(query_set), 1),
                len(intersection) / max(len(union), 1),
                weighted_overlap / weighted_query,
                math.log1p(len(document_tokens)),
                1.0 / position,
            ])
        return np.asarray(rows, dtype=np.float32)


def build_training_groups(
    questions: list[dict[str, Any]],
    retriever: CandidateRetriever,
    top_k: int,
) -> tuple[list[tuple[dict[str, Any], list[int]]], list[int]]:
    groups: list[tuple[dict[str, Any], list[int]]] = []
    sizes: list[int] = []
    for question in questions:
        indices = retriever.retrieve(question, top_k, include_relevant=True)
        groups.append((question, indices))
        sizes.append(len(indices))
    return groups, sizes


def labels_for(question: dict[str, Any], chunks: list[dict[str, Any]], indices: Iterable[int]) -> list[int]:
    gold = relevant_keys(question)
    return [int(chunk_key(chunks[index]) in gold) for index in indices]


def train_bge(
    train_questions: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    retriever: CandidateRetriever,
    model_dir: Path,
    model_name: str = "BAAI/bge-reranker-base",
    top_k: int = 20,
    epochs: int = 2,
    batch_size: int = 2,
    max_length: int = 256,
) -> Any:
    try:
        from sentence_transformers import CrossEncoder, InputExample
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise ImportError("Install sentence-transformers to train the BGE reranker") from exc

    examples: list[Any] = []
    groups, _ = build_training_groups(train_questions, retriever, top_k)
    for question, indices in groups:
        query = str(question.get("text", ""))
        for index, label in zip(indices, labels_for(question, chunks, indices)):
            examples.append(InputExample(texts=[query, retriever.texts[index]], label=float(label)))

    model = CrossEncoder(model_name, num_labels=1, max_length=max_length)
    loader = DataLoader(examples, shuffle=True, batch_size=batch_size)
    warmup_steps = math.ceil(len(loader) * epochs * 0.1)
    model.fit(
        train_dataloader=loader,
        epochs=epochs,
        warmup_steps=warmup_steps,
        output_path=str(model_dir),
        show_progress_bar=True,
        use_amp=True,
    )
    # `model` already contains the trained weights. Loading it again here would
    # temporarily keep two copies on the GPU and can exhaust low-VRAM cards.
    return model


def train_lambdamart(
    train_questions: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    retriever: CandidateRetriever,
    model_path: Path,
    top_k: int = 50,
) -> tuple[Any, LambdaMARTFeatures]:
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise ImportError("Install lightgbm to train LambdaMART") from exc

    feature_builder = LambdaMARTFeatures(retriever)
    groups, group_sizes = build_training_groups(train_questions, retriever, top_k)
    feature_parts: list[np.ndarray] = []
    labels: list[int] = []
    for question, indices in groups:
        feature_parts.append(feature_builder.transform(str(question.get("text", "")), indices))
        labels.extend(labels_for(question, chunks, indices))

    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        verbosity=-1,
    )
    model.fit(np.vstack(feature_parts), np.asarray(labels), group=group_sizes)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(model_path))
    return model, feature_builder


def _ranked_record(
    question: dict[str, Any], chunks: list[dict[str, Any]], indices: list[int], scores: np.ndarray
) -> dict[str, Any]:
    order = np.argsort(scores)[::-1]
    gold = relevant_keys(question)
    ranked = []
    for rank, offset in enumerate(order, start=1):
        index = indices[int(offset)]
        law_id, article_id = chunk_key(chunks[index])
        ranked.append({
            "rank": rank,
            "score": float(scores[int(offset)]),
            "law_id": law_id,
            "article_id": article_id,
            "chunk_index": chunks[index].get("metadata", {}).get("chunk_index"),
            "relevant": article_key(law_id, article_id) in gold,
        })
    first_relevant = next((item["rank"] for item in ranked if item["relevant"]), None)
    return {
        "question_id": question.get("question_id"),
        "relevant_articles": question.get("relevant_articles", []),
        "first_relevant_rank": first_relevant,
        "ranked_candidates": ranked,
    }


def evaluate_bge(model: Any, questions: list[dict[str, Any]], chunks: list[dict[str, Any]], retriever: CandidateRetriever, top_k: int) -> list[dict[str, Any]]:
    results = []
    for question in questions:
        indices = retriever.retrieve(question, top_k, include_relevant=False)
        pairs = [(str(question.get("text", "")), retriever.texts[index]) for index in indices]
        scores = np.asarray(model.predict(pairs, show_progress_bar=False)).reshape(-1)
        results.append(_ranked_record(question, chunks, indices, scores))
    return results


def evaluate_lambdamart(model: Any, feature_builder: LambdaMARTFeatures, questions: list[dict[str, Any]], chunks: list[dict[str, Any]], retriever: CandidateRetriever, top_k: int) -> list[dict[str, Any]]:
    results = []
    for question in questions:
        indices = retriever.retrieve(question, top_k, include_relevant=False)
        features = feature_builder.transform(str(question.get("text", "")), indices)
        scores = np.asarray(model.predict(features)).reshape(-1)
        results.append(_ranked_record(question, chunks, indices, scores))
    return results


def summarize_results(results: list[dict[str, Any]]) -> dict[str, float | int]:
    ranks = [item["first_relevant_rank"] for item in results]
    found = [rank for rank in ranks if rank is not None]
    total = len(results)
    return {
        "questions": total,
        "retrieval_recall": len(found) / total if total else 0.0,
        "mrr": sum(1.0 / rank for rank in found) / total if total else 0.0,
        "hit_at_1": sum(rank == 1 for rank in found) / total if total else 0.0,
        "hit_at_5": sum(rank <= 5 for rank in found) / total if total else 0.0,
        "hit_at_10": sum(rank <= 10 for rank in found) / total if total else 0.0,
    }
