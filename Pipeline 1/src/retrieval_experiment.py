"""Evaluate local retrieval and optional reranking without calling GPT."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def relative_path(value: str, config_path: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (config_path.parent / path).resolve()


def article_key(law_id: Any, article_id: Any) -> tuple[str, str]:
    return str(law_id).strip(), str(article_id).strip()


def gold_keys(question: dict[str, Any]) -> set[tuple[str, str]]:
    return {
        article_key(item.get("law_id", ""), item.get("article_id", ""))
        for item in question.get("relevant_articles", [])
    }


def retrieved_key(item: Any) -> tuple[str, str]:
    metadata = item.node.metadata
    return article_key(metadata.get("article_id", ""), metadata.get("text_id", ""))


def load_pipeline(config: dict[str, Any], config_path: Path, candidate_k: int) -> tuple[Any, Any, dict[str, str]]:
    try:
        import torch
        from llama_index.core import StorageContext, load_index_from_storage
    except ImportError as exc:
        raise ImportError(
            "Run: pip install llama-index pyyaml"
        ) from exc

    embedding_config = config["embedding"]
    provider = str(embedding_config["provider"])
    model_name = str(embedding_config["model"])
    index_config = config["index"]
    if index_config.get("framework") != "llama_index":
        raise ValueError("Only a persisted llama_index index is currently supported")
    if "path" not in index_config:
        raise ValueError("Missing required config value: index.path")
    index_path = relative_path(str(index_config["path"]), config_path)
    if not index_path.is_dir():
        raise FileNotFoundError(f"Local index not found: {index_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    local_path = embedding_config.get("local_path")
    embedding_source = str(relative_path(local_path, config_path)) if local_path else model_name
    if provider == "sentence_transformers":
        try:
            from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        except ImportError as exc:
            raise ImportError(
                "Run: pip install llama-index-embeddings-huggingface sentence-transformers"
            ) from exc
        embed_model = HuggingFaceEmbedding(model_name=embedding_source, device=device)
    elif provider == "openai":
        try:
            from llama_index.embeddings.openai import OpenAIEmbedding
        except ImportError as exc:
            raise ImportError("Run: pip install llama-index-embeddings-openai") from exc
        embed_model = OpenAIEmbedding(model=model_name)
    else:
        raise ValueError(f"Unsupported embedding.provider: {provider}")
    storage = StorageContext.from_defaults(persist_dir=str(index_path))
    index = load_index_from_storage(storage, embed_model=embed_model)
    retriever = index.as_retriever(similarity_top_k=min(candidate_k * 5, 500))

    reranker = None
    reranker_config = config.get("reranker", {})
    if reranker_config.get("enabled", False):
        reranker_type = str(reranker_config.get("type", "cross_encoder"))
        model_path = relative_path(str(reranker_config["model_path"]), config_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Local reranker model not found: {model_path}")
        if reranker_type == "cross_encoder":
            from sentence_transformers import CrossEncoder

            reranker = {"type": reranker_type, "model": CrossEncoder(str(model_path), device=device)}
        elif reranker_type == "lambdamart":
            try:
                import lightgbm as lgb
                from reranker.rerank import CandidateRetriever, LambdaMARTFeatures, chunk_key
            except ImportError as exc:
                raise ImportError("Run: pip install lightgbm scikit-learn") from exc

            chunks_path = relative_path(str(reranker_config["chunks_path"]), config_path)
            chunks = read_json(chunks_path)
            feature_retriever = CandidateRetriever(chunks)
            feature_builder = LambdaMARTFeatures(feature_retriever)
            first_chunk_by_article: dict[tuple[str, str], int] = {}
            for chunk_index, chunk in enumerate(chunks):
                first_chunk_by_article.setdefault(chunk_key(chunk), chunk_index)
            reranker = {
                "type": reranker_type,
                "model": lgb.Booster(model_file=str(model_path)),
                "features": feature_builder,
                "chunk_by_article": first_chunk_by_article,
            }
        else:
            raise ValueError(f"Unsupported reranker.type: {reranker_type}")

    info = {"index_path": str(index_path), "embedding_source": embedding_source, "device": device}
    return retriever, reranker, info


def unique_articles(items: list[Any], limit: int) -> list[dict[str, Any]]:
    articles: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for item in items:
        key = retrieved_key(item)
        if not all(key) or key in seen:
            continue
        seen.add(key)
        articles.append({
            "law_id": key[0],
            "article_id": key[1],
            "retrieval_score": float(item.score) if item.score is not None else None,
            "text": item.node.get_content(),
        })
        if len(articles) >= limit:
            break
    return articles


def rerank_articles(reranker: dict[str, Any], query: str, articles: list[dict[str, Any]], batch_size: int) -> list[dict[str, Any]]:
    if not articles:
        return []
    if reranker["type"] == "cross_encoder":
        scores = np.asarray(reranker["model"].predict(
            [(query, item["text"]) for item in articles],
            batch_size=batch_size,
            show_progress_bar=False,
        )).reshape(-1)
    else:
        chunk_map = reranker["chunk_by_article"]
        mapped_offsets, chunk_indices = [], []
        for offset, item in enumerate(articles):
            index = chunk_map.get(article_key(item["law_id"], item["article_id"]))
            if index is not None:
                mapped_offsets.append(offset)
                chunk_indices.append(index)
        scores = np.full(len(articles), -np.inf, dtype=np.float32)
        if chunk_indices:
            features = reranker["features"].transform(query, chunk_indices)
            predicted = np.asarray(reranker["model"].predict(features)).reshape(-1)
            scores[np.asarray(mapped_offsets)] = predicted
    reranked = []
    for offset in np.argsort(scores)[::-1]:
        item = dict(articles[int(offset)])
        item["reranker_score"] = float(scores[int(offset)])
        reranked.append(item)
    return reranked


def f_beta(precision: float, recall: float, beta: float) -> float:
    denominator = beta * beta * precision + recall
    return ((1 + beta * beta) * precision * recall / denominator) if denominator else 0.0


def query_metrics(ranked: list[dict[str, Any]], gold: set[tuple[str, str]], ks: list[int]) -> tuple[dict[str, float], int | None]:
    keys = [article_key(item["law_id"], item["article_id"]) for item in ranked]
    first_rank = next((rank for rank, key in enumerate(keys, 1) if key in gold), None)
    metrics: dict[str, float] = {}
    for k in ks:
        relevant = len(gold.intersection(keys[:k]))
        recall = relevant / len(gold) if gold else 0.0
        precision = relevant / k
        metrics[f"recall@{k}"] = recall
        metrics[f"precision@{k}"] = precision
        metrics[f"f1@{k}"] = f_beta(precision, recall, 1.0)
        metrics[f"f2@{k}"] = f_beta(precision, recall, 2.0)
    return metrics, first_rank


def public_articles(articles: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    return [{key: value for key, value in item.items() if key != "text"} for item in articles[:limit]]


def evaluate(config_path: Path) -> tuple[Path, Path]:
    with config_path.open("r", encoding="utf-8") as handle:
        config: dict[str, Any] = yaml.safe_load(handle)

    evaluation = config.get("evaluation", {})
    k_min, k_max = int(evaluation.get("k_min", 1)), int(evaluation.get("k_max", 15))
    if k_min < 1 or k_max < k_min:
        raise ValueError("evaluation.k_min/k_max are invalid")
    ks = list(range(k_min, k_max + 1))
    test_path = relative_path(str(evaluation.get("test_path", "../data/reranker_test_20.json")), config_path)
    result_dir = relative_path(str(evaluation.get("result_dir", "../result")), config_path)
    questions: list[dict[str, Any]] = read_json(test_path)

    reranker_config = config.get("reranker", {})
    reranker_enabled = bool(reranker_config.get("enabled", False))
    candidate_k = int(reranker_config.get("candidate_top_k", 50)) if reranker_enabled else k_max
    candidate_k = max(candidate_k, k_max)
    retriever, reranker, pipeline_info = load_pipeline(config, config_path, candidate_k)
    stages = ["retrieval"] + (["reranker"] if reranker is not None else [])
    metric_names = [f"{name}@{k}" for k in ks for name in ("recall", "precision", "f1", "f2")]
    totals = {stage: {name: 0.0 for name in metric_names} for stage in stages}
    mrr_totals = {stage: 0.0 for stage in stages}
    per_question, wrong_cases = [], []

    for number, question in enumerate(questions, 1):
        query, gold = str(question.get("text", "")), gold_keys(question)
        raw_articles = unique_articles(retriever.retrieve(query), candidate_k)
        rankings = {"retrieval": raw_articles}
        if reranker is not None:
            rankings["reranker"] = rerank_articles(
                reranker, query, raw_articles, int(reranker_config.get("batch_size", 8))
            )

        stage_records = {}
        for stage, ranked in rankings.items():
            metrics, first_rank = query_metrics(ranked, gold, ks)
            for name, value in metrics.items():
                totals[stage][name] += value
            if first_rank is not None:
                mrr_totals[stage] += 1.0 / first_rank
            top_keys = {article_key(item["law_id"], item["article_id"]) for item in ranked[:k_max]}
            missing = gold - top_keys
            top1_correct = bool(ranked and article_key(ranked[0]["law_id"], ranked[0]["article_id"]) in gold)
            stage_records[stage] = {
                "first_relevant_rank": first_rank,
                "metrics": metrics,
                "ranked_articles": public_articles(ranked, k_max),
            }
            if not top1_correct or missing:
                reasons = (["top_1_not_relevant"] if not top1_correct else []) + (
                    [f"missing_gold_in_top_{k_max}"] if missing else []
                )
                wrong_cases.append({
                    "question_id": question.get("question_id"), "question": query,
                    "stage": stage, "reasons": reasons,
                    "gold_articles": [{"law_id": law, "article_id": article} for law, article in sorted(gold)],
                    "missing_articles": [{"law_id": law, "article_id": article} for law, article in sorted(missing)],
                    **stage_records[stage],
                })

        per_question.append({
            "question_id": question.get("question_id"), "question": query,
            "gold_articles": [{"law_id": law, "article_id": article} for law, article in sorted(gold)],
            "stages": stage_records,
        })
        if number % 20 == 0 or number == len(questions):
            print(f"Evaluated {number}/{len(questions)}")

    count = len(questions)
    aggregate = {}
    for stage in stages:
        aggregate[stage] = {name: total / count if count else 0.0 for name, total in totals[stage].items()}
        aggregate[stage]["mrr"] = mrr_totals[stage] / count if count else 0.0

    experiment_name = str(config.get("experiment", {}).get("name", "retrieval_experiment"))
    result_path = result_dir / f"{experiment_name}_results.json"
    wrong_path = result_dir / f"{experiment_name}_wrong_cases.json"
    write_json(result_path, {
        "experiment": experiment_name, "pipeline": pipeline_info, "test_path": str(test_path),
        "questions": count, "evaluated_k": ks, "reranker_enabled": reranker_enabled,
        "metrics": aggregate, "per_question": per_question,
    })
    write_json(wrong_path, {
        "definition": f"Top-1 is wrong or a gold article is missing from top-{k_max}",
        "count": len(wrong_cases), "cases": wrong_cases,
    })
    print(json.dumps(aggregate, ensure_ascii=False, indent=2))
    print(f"Full results: {result_path}")
    print(f"Wrong/missed cases: {wrong_path}")
    return result_path, wrong_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args().config.resolve())
