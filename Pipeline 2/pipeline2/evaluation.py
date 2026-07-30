from __future__ import annotations

import re
from statistics import mean
from typing import Any

import pandas as pd

from pipeline2.data import normalize_text


def normalize_tf_answer(value: Any) -> str:
    text = normalize_text(value).lower()
    if "đúng" in text:
        return "Đúng"
    if "sai" in text:
        return "Sai"
    return ""


def normalize_option(value: Any) -> str:
    text = normalize_text(value).upper()
    match = re.search(r"\b([ABCD])\b", text)
    return match.group(1) if match else ""


def semantic_similarity(gold: str, pred: str, st_model=None) -> float:
    gold = normalize_text(gold)
    pred = normalize_text(pred)
    if not gold or not pred:
        return 0.0
    if st_model is not None:
        from sentence_transformers import util

        emb = st_model.encode([gold, pred], convert_to_tensor=True, normalize_embeddings=True)
        return float(util.cos_sim(emb[0], emb[1]).item())

    from difflib import SequenceMatcher

    return float(SequenceMatcher(None, gold, pred).ratio())


def calculate_metrics_at_k(retrieved_ids: list[str], expected_articles: list[str], k_values=(1, 3, 5, 10)):
    expected = set(expected_articles)
    if not expected:
        return None

    metrics: dict[str, float] = {}
    for k in k_values:
        top_k = set(retrieved_ids[:k])
        relevant = len(top_k & expected)
        precision = relevant / k if k else 0.0
        recall = relevant / len(expected)
        f2 = (5 * precision * recall) / (4 * precision + recall) if precision + recall else 0.0
        metrics[f"P@{k}"] = precision
        metrics[f"R@{k}"] = recall
        metrics[f"F2@{k}"] = f2
    return metrics


def summarize_results(records: list[dict[str, Any]], k_values=(1, 3, 5, 10)) -> dict[str, Any]:
    retrieval_sums = {f"{m}@{k}": 0.0 for m in ("P", "R", "F2") for k in k_values}
    valid_retrieval = 0
    tf_correct = tf_total = mcq_correct = mcq_total = 0
    essay_scores: list[float] = []

    for record in records:
        metrics = record["retrieval_info"].get("metrics_at_k") or {}
        if metrics:
            valid_retrieval += 1
            for key, value in metrics.items():
                retrieval_sums[key] += value

        qtype = record["question_type"]
        gen = record.get("generation_metrics", {})
        if qtype == "Đúng/Sai":
            tf_total += 1
            tf_correct += int(gen.get("accuracy", 0))
        elif qtype == "Trắc nghiệm":
            mcq_total += 1
            mcq_correct += int(gen.get("accuracy", 0))
        else:
            essay_scores.append(float(gen.get("semantic_similarity", 0.0)))

    retrieval_macro = {
        key: value / valid_retrieval for key, value in retrieval_sums.items()
    } if valid_retrieval else {}

    return {
        "total_questions": len(records),
        "valid_retrieval_questions": valid_retrieval,
        "retrieval_macro_metrics": retrieval_macro,
        "generation_metrics": {
            "dung_sai_acc": tf_correct / tf_total if tf_total else 0.0,
            "mcq_acc": mcq_correct / mcq_total if mcq_total else 0.0,
            "tu_luan_sim": mean(essay_scores) if essay_scores else 0.0,
        },
    }


def article_ids_from_indices(law_df: pd.DataFrame, indices: list[int]) -> list[str]:
    return [
        f"{str(law_df.iloc[idx]['law_id']).strip()}_{str(law_df.iloc[idx]['article_id']).strip()}"
        for idx in indices
    ]
