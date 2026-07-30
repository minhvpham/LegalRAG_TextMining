"""Run full RAG evaluation from YAML config: retrieval, optional reranking, and answer generation."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")
ENV_PATH = DEFAULT_CONFIG.resolve().parents[1] / ".env"
JSON_BLOCK_PATTERN = re.compile(r"\{.*\}", re.DOTALL)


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


def load_openai_api_key(env_path: Path = ENV_PATH) -> None:
    if os.environ.get("OPENAI_API_KEY") or not env_path.exists():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", maxsplit=1)
        if name.strip() == "OPENAI_API_KEY" and value.strip():
            os.environ["OPENAI_API_KEY"] = value.strip().strip('"').strip("'")
            return


def article_key(law_id: Any, article_id: Any) -> tuple[str, str]:
    return str(law_id).strip(), str(article_id).strip()


def gold_keys(question: dict[str, Any]) -> set[tuple[str, str]]:
    return {
        article_key(item.get("law_id", ""), item.get("article_id", ""))
        for item in question.get("relevant_articles", [])
    }


def retrieved_key_from_node(node: Any) -> tuple[str, str]:
    metadata = node.metadata if hasattr(node, "metadata") else node.node.metadata
    return article_key(metadata.get("article_id", ""), metadata.get("text_id", ""))


def build_retrieval_query(item: dict[str, Any]) -> str:
    qtype = str(item.get("question_type", "")).strip()
    text = str(item.get("text", "")).strip()
    if qtype == "Trắc nghiệm":
        choices = item.get("choices", {})
        choices_text = " | ".join(f"{key}. {value}" for key, value in choices.items())
        return f"[Loai: Trac nghiem] {text} Lua chon: {choices_text}"
    if qtype == "Đúng/Sai":
        return f"[Loai: Dung/Sai] {text}"
    return f"[Loai: Tu luan] {text}"


def build_user_question_for_llm(item: dict[str, Any]) -> str:
    qtype = str(item.get("question_type", "")).strip()
    text = str(item.get("text", "")).strip()
    if qtype == "Trắc nghiệm":
        choices = item.get("choices", {})
        choices_text = "\n".join(f"{key}. {value}" for key, value in choices.items())
        return (
            f"Loại câu hỏi: {qtype}\n"
            f"Câu hỏi: {text}\n"
            f"Lựa chọn:\n{choices_text}\n"
            "Yêu cầu: Chọn đúng 1 đáp án A/B/C/D và trả JSON đúng schema."
        )
    if qtype == "Đúng/Sai":
        return (
            f"Loại câu hỏi: {qtype}\n"
            f"Câu hỏi: {text}\n"
            "Yêu cầu: Chỉ kết luận Đúng hoặc Sai và trả JSON đúng schema."
        )
    return (
        f"Loại câu hỏi: {qtype or 'Tự luận'}\n"
        f"Câu hỏi: {text}\n"
        "Yêu cầu: Trả lời ngắn gọn, đúng trọng tâm và trả JSON đúng schema."
    )


def build_system_prompt(context: str, question: str) -> str:
    return f"""Bạn là chuyên gia luật Việt Nam. Chỉ dùng thông tin trong Ngữ cảnh.

Ngữ cảnh:
{context}

{question}

BẮT BUỘC trả về JSON hợp lệ, không thêm chữ ngoài JSON:
{{
  "question_type": "...",
  "answer": "...",
  "selected_option": "A|B|C|D|null",
  "verdict": "Đúng|Sai|null",
  "citations": ["Điều ...", "..."],
  "reasoning": "..."
}}

Quy tắc:
- Nếu Trắc nghiệm: answer là nội dung đáp án hoặc ký hiệu đáp án, selected_option phải có A/B/C/D.
- Nếu Đúng/Sai: verdict phải là Đúng hoặc Sai.
- Nếu Tự luận: selected_option và verdict phải là null.
- citations phải nêu điều luật liên quan."""


def parse_json_response(raw_output: str) -> dict[str, Any]:
    raw_output = raw_output.strip()
    try:
        return json.loads(raw_output)
    except json.JSONDecodeError:
        match = JSON_BLOCK_PATTERN.search(raw_output)
        if not match:
            return {}
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}


def normalize_option(value: Any) -> str:
    text = str(value or "").strip().upper()
    return text if text in {"A", "B", "C", "D"} else ""


def normalize_tf_answer(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"đúng", "dung", "true"}:
        return "Đúng"
    if text in {"sai", "false"}:
        return "Sai"
    return ""


class TfidfRetriever:
    def __init__(self, chunks: list[dict[str, Any]], top_k: int) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._chunks = chunks
        self._top_k = top_k
        self._corpus = [str(chunk.get("page_content", "")) for chunk in chunks]
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            max_features=50000,
        )
        self._matrix = self._vectorizer.fit_transform(self._corpus)

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        from sklearn.metrics.pairwise import cosine_similarity

        limit = top_k or self._top_k
        query_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._matrix).ravel()
        top_indices = scores.argsort()[::-1][:limit]
        results = []
        for index in top_indices:
            chunk = self._chunks[int(index)]
            metadata = chunk.get("metadata", {})
            results.append({
                "law_id": str(metadata.get("article_id", "")).strip(),
                "article_id": str(metadata.get("text_id", "")).strip(),
                "retrieval_score": float(scores[int(index)]),
                "text": str(chunk.get("page_content", "")),
            })
        return results


def load_vector_retriever(config: dict[str, Any], config_path: Path, candidate_k: int) -> tuple[Any, dict[str, Any]]:
    import torch
    from llama_index.core import StorageContext, load_index_from_storage

    embedding_config = config["embedding"]
    provider = str(embedding_config["provider"])
    model_name = str(embedding_config["model"])
    index_path = relative_path(str(config["index"]["path"]), config_path)
    if not index_path.is_dir():
        raise FileNotFoundError(f"Local index not found: {index_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if provider == "sentence_transformers":
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding

        local_path = embedding_config.get("local_path")
        embedding_source = str(relative_path(local_path, config_path)) if local_path else model_name
        embed_model = HuggingFaceEmbedding(model_name=embedding_source, device=device)
    elif provider == "openai":
        from llama_index.embeddings.openai import OpenAIEmbedding

        embedding_source = model_name
        embed_model = OpenAIEmbedding(model=model_name)
    else:
        raise ValueError(f"Unsupported embedding.provider: {provider}")

    storage = StorageContext.from_defaults(persist_dir=str(index_path))
    index = load_index_from_storage(storage, embed_model=embed_model)
    retriever = index.as_retriever(similarity_top_k=min(candidate_k * 5, 500))
    return retriever, {
        "index_path": str(index_path),
        "embedding_source": embedding_source,
        "device": device,
        "retrieval_type": "vector",
    }


def unique_articles(items: list[Any], limit: int) -> list[dict[str, Any]]:
    articles: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for item in items:
        key = retrieved_key_from_node(item)
        if not all(key) or key in seen:
            continue
        seen.add(key)
        node = item.node if hasattr(item, "node") else item
        score = item.score if hasattr(item, "score") else item.get("retrieval_score")
        articles.append({
            "law_id": key[0],
            "article_id": key[1],
            "retrieval_score": float(score) if score is not None else None,
            "text": node.get_content() if hasattr(node, "get_content") else str(item.get("text", "")),
        })
        if len(articles) >= limit:
            break
    return articles


class HybridRetriever:
    def __init__(
        self,
        vector_retriever: Any,
        tfidf_retriever: TfidfRetriever,
        vector_weight: float,
        tfidf_weight: float,
        candidate_k: int,
    ) -> None:
        self._vector_retriever = vector_retriever
        self._tfidf_retriever = tfidf_retriever
        self._vector_weight = vector_weight
        self._tfidf_weight = tfidf_weight
        self._candidate_k = candidate_k

    def retrieve(self, query: str) -> list[dict[str, Any]]:
        vector_items = unique_articles(self._vector_retriever.retrieve(query), self._candidate_k * 3)
        tfidf_items = self._tfidf_retriever.retrieve(query, top_k=self._candidate_k * 3)

        vector_rank = {article_key(item["law_id"], item["article_id"]): rank for rank, item in enumerate(vector_items, 1)}
        tfidf_rank = {article_key(item["law_id"], item["article_id"]): rank for rank, item in enumerate(tfidf_items, 1)}
        merged: dict[tuple[str, str], dict[str, Any]] = {}

        for item in vector_items + tfidf_items:
            key = article_key(item["law_id"], item["article_id"])
            merged.setdefault(key, dict(item))

        for key, item in merged.items():
            vector_score = 1.0 / vector_rank[key] if key in vector_rank else 0.0
            tfidf_score = 1.0 / tfidf_rank[key] if key in tfidf_rank else 0.0
            item["hybrid_score"] = self._vector_weight * vector_score + self._tfidf_weight * tfidf_score
            item["vector_rank"] = vector_rank.get(key)
            item["tfidf_rank"] = tfidf_rank.get(key)

        ranked = sorted(merged.values(), key=lambda item: item["hybrid_score"], reverse=True)
        return ranked[: self._candidate_k]


def load_retrieval_pipeline(config: dict[str, Any], config_path: Path, candidate_k: int) -> tuple[Any, dict[str, Any]]:
    retrieval_config = config.get("retrieval", {})
    retrieval_type = str(retrieval_config.get("type", "similarity"))
    vector_retriever, info = load_vector_retriever(config, config_path, candidate_k)

    if retrieval_type != "hybrid":
        return vector_retriever, info

    chunks_path = retrieval_config.get("chunks_path") or config.get("reranker", {}).get("chunks_path")
    if not chunks_path:
        raise ValueError("retrieval.chunks_path or reranker.chunks_path is required for hybrid retrieval")
    chunks = read_json(relative_path(str(chunks_path), config_path))
    tfidf_retriever = TfidfRetriever(chunks, candidate_k)
    hybrid = HybridRetriever(
        vector_retriever=vector_retriever,
        tfidf_retriever=tfidf_retriever,
        vector_weight=float(retrieval_config.get("vector_weight", 0.5)),
        tfidf_weight=float(retrieval_config.get("tfidf_weight", 0.5)),
        candidate_k=candidate_k,
    )
    info.update({
        "retrieval_type": "hybrid",
        "tfidf_chunks_path": str(relative_path(str(chunks_path), config_path)),
        "vector_weight": float(retrieval_config.get("vector_weight", 0.7)),
        "tfidf_weight": float(retrieval_config.get("tfidf_weight", 0.3)),
    })
    return hybrid, info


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


def load_reranker(config: dict[str, Any], config_path: Path) -> dict[str, Any] | None:
    reranker_config = config.get("reranker", {})
    if not reranker_config.get("enabled", False):
        return None

    reranker_type = str(reranker_config.get("type", "cross_encoder"))
    model_path = relative_path(str(reranker_config["model_path"]), config_path)
    if reranker_type == "cross_encoder":
        import torch
        from sentence_transformers import CrossEncoder

        device = "cuda" if torch.cuda.is_available() else "cpu"
        return {"type": reranker_type, "model": CrossEncoder(str(model_path), device=device)}

    if reranker_type == "lambdamart":
        import lightgbm as lgb
        from reranker.rerank import CandidateRetriever, LambdaMARTFeatures, chunk_key

        chunks_path = relative_path(str(reranker_config["chunks_path"]), config_path)
        chunks = read_json(chunks_path)
        feature_retriever = CandidateRetriever(chunks)
        feature_builder = LambdaMARTFeatures(feature_retriever)
        first_chunk_by_article: dict[tuple[str, str], int] = {}
        for chunk_index, chunk in enumerate(chunks):
            first_chunk_by_article.setdefault(chunk_key(chunk), chunk_index)
        return {
            "type": reranker_type,
            "model": lgb.Booster(model_file=str(model_path)),
            "features": feature_builder,
            "chunk_by_article": first_chunk_by_article,
        }
    raise ValueError(f"Unsupported reranker.type: {reranker_type}")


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


def average_precision_at_k(keys: list[tuple[str, str]], gold: set[tuple[str, str]], k: int) -> float:
    hits = 0
    score = 0.0
    for rank, key in enumerate(keys[:k], 1):
        if key in gold:
            hits += 1
            score += hits / rank
    return score / min(len(gold), k) if gold else 0.0


def retrieval_summary_record(query: str, gold: set[tuple[str, str]], ranked: list[dict[str, Any]], k: int) -> dict[str, Any]:
    keys = [article_key(item["law_id"], item["article_id"]) for item in ranked]
    hits = len(gold.intersection(keys[:k]))
    return {
        "question": query,
        "expected_articles": [{"law_id": law, "article_id": article} for law, article in sorted(gold)],
        "retrieved_articles": [{"law_id": item["law_id"], "article_id": item["article_id"]} for item in ranked[:k]],
        "is_hit": hits > 0,
        "precision": hits / k if k else 0.0,
        "recall": hits / len(gold) if gold else 0.0,
        "average_precision": average_precision_at_k(keys, gold, k),
        "hits": hits,
    }


def format_context(articles: list[dict[str, Any]], limit: int) -> str:
    if not articles:
        return "Không tìm thấy nội dung phù hợp trong cơ sở dữ liệu."
    blocks = []
    for item in articles[:limit]:
        blocks.append(
            f"Luật: {item['law_id']}\n"
            f"Điều {item['article_id']}:\n"
            f"{item.get('text', '').strip()}"
        )
    return "\n\n---\n\n".join(blocks)


def call_openai_answer(model: str, temperature: float, prompt: str) -> str:
    from openai import OpenAI

    load_openai_api_key()
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set")
    if model.strip() in {"", "gpt"}:
        raise ValueError(
            "Invalid OpenAI model in config. Set answering.model to a real model id such as 'gpt-4o-mini'."
        )
    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content or ""


def evaluate_answers(
    questions: list[dict[str, Any]],
    rankings_by_question: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    answering_config = config.get("answering", {})
    provider = str(answering_config.get("provider", "openai"))
    model = str(answering_config.get("model", "gpt-4o-mini"))
    temperature = float(answering_config.get("temperature", 0))
    max_context_chunks = int(answering_config.get("max_context_chunks", 5))

    detailed: list[dict[str, Any]] = []
    tf_total = tf_correct = mcq_total = mcq_correct = 0

    for question, ranking_info in zip(questions, rankings_by_question):
        ranked_articles = ranking_info["final_ranked_articles"]
        query_for_llm = build_user_question_for_llm(question)
        prompt = build_system_prompt(format_context(ranked_articles, max_context_chunks), query_for_llm)
        if provider != "openai":
            raise ValueError(f"Unsupported answering.provider: {provider}")
        raw_output = call_openai_answer(model=model, temperature=temperature, prompt=prompt)
        parsed = parse_json_response(raw_output)

        pred_answer = str(parsed.get("answer", "")).strip()
        pred_option = normalize_option(parsed.get("selected_option", ""))
        pred_verdict = normalize_tf_answer(parsed.get("verdict", ""))
        if not pred_option:
            pred_option = normalize_option(pred_answer)
        if not pred_verdict:
            pred_verdict = normalize_tf_answer(pred_answer)

        qtype = str(question.get("question_type", "")).strip()
        record: dict[str, Any] = {
            "question_id": question.get("question_id"),
            "question_type": qtype,
            "question": question.get("text", ""),
            "raw_output": raw_output,
            "parsed_output": parsed,
            "metrics": {},
        }

        if qtype == "Đúng/Sai":
            gold_tf = normalize_tf_answer(question.get("answer", ""))
            is_correct = pred_verdict == gold_tf
            tf_total += 1
            tf_correct += int(is_correct)
            record["metrics"] = {
                "accuracy": 1 if is_correct else 0,
                "is_correct": is_correct,
                "gold_verdict": gold_tf,
                "pred_verdict": pred_verdict,
            }
        elif qtype == "Trắc nghiệm":
            gold_option = normalize_option(question.get("answer", ""))
            is_correct = pred_option == gold_option
            mcq_total += 1
            mcq_correct += int(is_correct)
            record["metrics"] = {
                "accuracy": 1 if is_correct else 0,
                "is_correct": is_correct,
                "gold_option": gold_option,
                "pred_option": pred_option,
            }
        else:
            record["metrics"] = {
                "accuracy": None,
                "is_correct": None,
            }
        detailed.append(record)

    total_classification = tf_total + mcq_total
    total_correct = tf_correct + mcq_correct
    summary = {
        "dung_sai": {
            "total": tf_total,
            "correct": tf_correct,
            "accuracy": round(tf_correct / tf_total, 4) if tf_total else None,
        },
        "trac_nghiem": {
            "total": mcq_total,
            "correct": mcq_correct,
            "accuracy": round(mcq_correct / mcq_total, 4) if mcq_total else None,
        },
        "overall_classification_accuracy": round(total_correct / total_classification, 4) if total_classification else None,
    }
    return {"summary": summary, "detailed_results": detailed}


def evaluate(config_path: Path) -> tuple[Path, Path]:
    with config_path.open("r", encoding="utf-8") as handle:
        config: dict[str, Any] = yaml.safe_load(handle)

    evaluation = config.get("evaluation", {})
    k_min = int(evaluation.get("k_min", 1))
    k_max = int(evaluation.get("k_max", 15))
    if k_min < 1 or k_max < k_min:
        raise ValueError("evaluation.k_min/k_max are invalid")
    ks = list(range(k_min, k_max + 1))
    test_path = relative_path(str(evaluation.get("test_path", "../data/reranker_test_20.json")), config_path)
    result_dir = relative_path(str(evaluation.get("result_dir", "../result")), config_path)
    questions: list[dict[str, Any]] = read_json(test_path)

    reranker_config = config.get("reranker", {})
    reranker_enabled = bool(reranker_config.get("enabled", False))
    candidate_k = int(reranker_config.get("candidate_top_k", 50)) if reranker_enabled else int(config.get("retrieval", {}).get("top_k", k_max))
    candidate_k = max(candidate_k, k_max)

    retriever, pipeline_info = load_retrieval_pipeline(config, config_path, candidate_k)
    reranker = load_reranker(config, config_path)
    stages = ["retrieval"] + (["reranker"] if reranker is not None else [])

    metric_names = [f"{name}@{k}" for k in ks for name in ("recall", "precision", "f1", "f2")]
    totals = {stage: {name: 0.0 for name in metric_names} for stage in stages}
    mrr_totals = {stage: 0.0 for stage in stages}
    map_totals = {stage: 0.0 for stage in stages}
    retrieval_details: list[dict[str, Any]] = []
    answer_inputs: list[dict[str, Any]] = []
    wrong_cases: list[dict[str, Any]] = []

    for number, question in enumerate(questions, 1):
        query = build_retrieval_query(question)
        gold = gold_keys(question)
        initial_items = retriever.retrieve(query)
        raw_articles = initial_items if initial_items and isinstance(initial_items[0], dict) else unique_articles(initial_items, candidate_k)
        raw_articles = raw_articles[:candidate_k]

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
            map_totals[stage] += average_precision_at_k(
                [article_key(item["law_id"], item["article_id"]) for item in ranked],
                gold,
                k_max,
            )
            top_keys = {article_key(item["law_id"], item["article_id"]) for item in ranked[:k_max]}
            missing = gold - top_keys
            top1_correct = bool(ranked and article_key(ranked[0]["law_id"], ranked[0]["article_id"]) in gold)
            stage_records[stage] = {
                "first_relevant_rank": first_rank,
                "metrics": metrics,
                "ranked_articles": [{key: value for key, value in item.items() if key != "text"} for item in ranked[:k_max]],
            }
            if not top1_correct or missing:
                reasons = (["top_1_not_relevant"] if not top1_correct else []) + ([f"missing_gold_in_top_{k_max}"] if missing else [])
                wrong_cases.append({
                    "question_id": question.get("question_id"),
                    "question": query,
                    "stage": stage,
                    "reasons": reasons,
                    "gold_articles": [{"law_id": law, "article_id": article} for law, article in sorted(gold)],
                    "missing_articles": [{"law_id": law, "article_id": article} for law, article in sorted(missing)],
                    **stage_records[stage],
                })

        retrieval_details.append({
            "question_id": question.get("question_id"),
            "question": query,
            "gold_articles": [{"law_id": law, "article_id": article} for law, article in sorted(gold)],
            "stages": stage_records,
        })
        final_stage = "reranker" if reranker is not None else "retrieval"
        answer_inputs.append({
            "question_id": question.get("question_id"),
            "final_stage": final_stage,
            "final_ranked_articles": rankings[final_stage],
        })

        if number % 20 == 0 or number == len(questions):
            print(f"Evaluated retrieval {number}/{len(questions)}")

    count = len(questions)
    retrieval_metrics = {}
    for stage in stages:
        retrieval_metrics[stage] = {name: total / count if count else 0.0 for name, total in totals[stage].items()}
        retrieval_metrics[stage]["mrr"] = mrr_totals[stage] / count if count else 0.0
        retrieval_metrics[stage]["map@k_max"] = map_totals[stage] / count if count else 0.0

    answer_eval = evaluate_answers(questions, answer_inputs, config)
    experiment_name = str(config.get("experiment", {}).get("name", "full_experiment"))
    result_path = result_dir / f"{experiment_name}_full_results.json"
    wrong_path = result_dir / f"{experiment_name}_wrong_cases.json"
    write_json(result_path, {
        "experiment": experiment_name,
        "pipeline": {
            **pipeline_info,
            "reranker_enabled": reranker_enabled,
            "answering_provider": config.get("answering", {}).get("provider"),
            "answering_model": config.get("answering", {}).get("model"),
        },
        "test_path": str(test_path),
        "questions": count,
        "evaluated_k": ks,
        "retrieval_metrics": retrieval_metrics,
        "retrieval_per_question": retrieval_details,
        "answer_metrics": answer_eval["summary"],
        "answer_detailed_results": answer_eval["detailed_results"],
    })
    write_json(wrong_path, {
        "definition": f"Top-1 is wrong or a gold article is missing from top-{k_max}",
        "count": len(wrong_cases),
        "cases": wrong_cases,
    })
    print(json.dumps({
        "retrieval_metrics": retrieval_metrics,
        "answer_metrics": answer_eval["summary"],
    }, ensure_ascii=False, indent=2))
    print(f"Full results: {result_path}")
    print(f"Wrong/missed cases: {wrong_path}")
    return result_path, wrong_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args().config.resolve())
