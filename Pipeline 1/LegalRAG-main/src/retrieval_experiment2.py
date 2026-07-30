"""Evaluate tree and keyword retrieval without depending on config.yaml."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
INDEX_ROOT = DATA_DIR / "indexes"
RESULT_DIR = PROJECT_ROOT / "result"
DEFAULT_TEST_PATH = DATA_DIR / "reranker_test_20.json"
DEFAULT_EXPERIMENT_NAME = "tree_keyword_experiment"
DEFAULT_K_MIN = 1
DEFAULT_K_MAX = 15

INDEX_SPECS = {
    "tree": INDEX_ROOT / "tree",
    "keyword": INDEX_ROOT / "keyword",
}

EMBED_MODELS = {
    "e5": "intfloat/multilingual-e5-base",
    "bge": "BAAI/bge-m3",
}


class EmbeddingTreeRetriever:
    """Traverse the persisted tree by embedding similarity level by level."""

    def __init__(self, index: Any, embed_model: Any, top_k: int) -> None:
        self._index = index
        self._index_struct = index.index_struct
        self._docstore = index.docstore
        self._embed_model = embed_model
        self._top_k = top_k

    def retrieve(self, query: str) -> list[Any]:
        from llama_index.core.schema import MetadataMode, NodeWithScore, QueryBundle

        query_bundle = QueryBundle(query_str=query)
        query_embedding = self._embed_model.get_agg_embedding_from_queries(
            query_bundle.embedding_strs
        )
        current_node_ids = list(self._index_struct.root_nodes.values())

        while current_node_ids:
            current_nodes = [self._docstore.get_node(node_id) for node_id in current_node_ids]
            scored_nodes = self._score_nodes(current_nodes, query_embedding, MetadataMode.EMBED)
            selected_nodes = scored_nodes[: self._top_k]

            next_node_ids: list[str] = []
            for item in selected_nodes:
                child_ids = self._index_struct.node_id_to_children_ids.get(item.node.node_id, [])
                next_node_ids.extend(child_ids)
            if not next_node_ids:
                return selected_nodes
            current_node_ids = next_node_ids

        return []

    def _score_nodes(self, nodes: list[Any], query_embedding: list[float], metadata_mode: Any) -> list[Any]:
        from llama_index.core.schema import NodeWithScore

        scored_nodes: list[NodeWithScore] = []
        for node in nodes:
            if node.embedding is None:
                node.embedding = self._embed_model.get_text_embedding(
                    node.get_content(metadata_mode=metadata_mode)
                )
            score = float(self._embed_model.similarity(query_embedding, node.embedding))
            scored_nodes.append(NodeWithScore(node=node, score=score))
        scored_nodes.sort(
            key=lambda item: item.score if item.score is not None else float("-inf"),
            reverse=True,
        )
        return scored_nodes


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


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


def load_tree_embed_model(model_name: str) -> tuple[Any, str]:
    import torch
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embed_model = HuggingFaceEmbedding(model_name=EMBED_MODELS[model_name], device=device)
    return embed_model, device


def load_retriever(index_name: str, top_k: int, tree_mode: str, tree_embed_model_name: str) -> tuple[Any, dict[str, str]]:
    from llama_index.core import StorageContext, load_index_from_storage
    from llama_index.core.llms import MockLLM

    index_path = INDEX_SPECS[index_name]
    if not index_path.is_dir():
        raise FileNotFoundError(f"Local index not found: {index_path}")

    storage = StorageContext.from_defaults(persist_dir=str(index_path))
    index = load_index_from_storage(storage, llm=MockLLM())

    info = {
        "index_path": str(index_path),
        "index_type": index_name,
        "llm": "MockLLM",
    }
    if index_name == "tree":
        if tree_mode == "all_leaf":
            retriever = index.as_retriever(retriever_mode="all_leaf")
            info["retriever_mode"] = "all_leaf"
        else:
            embed_model, device = load_tree_embed_model(tree_embed_model_name)
            retriever = EmbeddingTreeRetriever(
                index=index,
                embed_model=embed_model,
                top_k=top_k,
            )
            info["retriever_mode"] = "embedding_tree_traversal"
            info["embedding_source"] = EMBED_MODELS[tree_embed_model_name]
            info["device"] = device
    elif index_name == "keyword":
        retriever = index.as_retriever(retriever_mode="simple", num_chunks_per_query=top_k)
        info["retriever_mode"] = "simple"
    else:
        raise ValueError(f"Unsupported index: {index_name}")
    return retriever, info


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


def evaluate(
    test_path: Path,
    result_dir: Path,
    experiment_name: str,
    k_min: int,
    k_max: int,
    tree_mode: str,
    tree_embed_model_name: str,
) -> tuple[Path, Path]:
    try:
        import llama_index  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Run: pip install llama-index llama-index-embeddings-huggingface"
        ) from exc

    if k_min < 1 or k_max < k_min:
        raise ValueError("k_min/k_max are invalid")
    if not test_path.is_file():
        raise FileNotFoundError(f"Test file not found: {test_path}")

    ks = list(range(k_min, k_max + 1))
    questions: list[dict[str, Any]] = read_json(test_path)
    stages = ["tree", "keyword"]

    retrievers: dict[str, Any] = {}
    pipeline_info: dict[str, dict[str, str]] = {}
    for stage in stages:
        retriever, info = load_retriever(stage, k_max, tree_mode, tree_embed_model_name)
        retrievers[stage] = retriever
        pipeline_info[stage] = info

    metric_names = [f"{name}@{k}" for k in ks for name in ("recall", "precision", "f1", "f2")]
    totals = {stage: {name: 0.0 for name in metric_names} for stage in stages}
    mrr_totals = {stage: 0.0 for stage in stages}
    per_question, wrong_cases = [], []

    for number, question in enumerate(questions, 1):
        query, gold = str(question.get("text", "")), gold_keys(question)
        stage_records = {}

        for stage in stages:
            ranked = unique_articles(retrievers[stage].retrieve(query), k_max)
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
                    "question_id": question.get("question_id"),
                    "question": query,
                    "stage": stage,
                    "reasons": reasons,
                    "gold_articles": [{"law_id": law, "article_id": article} for law, article in sorted(gold)],
                    "missing_articles": [{"law_id": law, "article_id": article} for law, article in sorted(missing)],
                    **stage_records[stage],
                })

        per_question.append({
            "question_id": question.get("question_id"),
            "question": query,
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

    result_path = result_dir / f"{experiment_name}_results.json"
    wrong_path = result_dir / f"{experiment_name}_wrong_cases.json"
    write_json(result_path, {
        "experiment": experiment_name,
        "pipeline": pipeline_info,
        "test_path": str(test_path),
        "questions": count,
        "evaluated_k": ks,
        "metrics": aggregate,
        "per_question": per_question,
    })
    write_json(wrong_path, {
        "definition": f"Top-1 is wrong or a gold article is missing from top-{k_max}",
        "count": len(wrong_cases),
        "cases": wrong_cases,
    })
    print(json.dumps(aggregate, ensure_ascii=False, indent=2))
    print(f"Full results: {result_path}")
    print(f"Wrong/missed cases: {wrong_path}")
    return result_path, wrong_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-path", type=Path, default=DEFAULT_TEST_PATH)
    parser.add_argument("--result-dir", type=Path, default=RESULT_DIR)
    parser.add_argument("--experiment-name", default=DEFAULT_EXPERIMENT_NAME)
    parser.add_argument("--k-min", type=int, default=DEFAULT_K_MIN)
    parser.add_argument("--k-max", type=int, default=DEFAULT_K_MAX)
    parser.add_argument(
        "--tree-mode",
        choices=("all_leaf", "embedding"),
        default="all_leaf",
        help="all_leaf chay hoan toan local; embedding dung e5/bge de chon leaf cho tree index.",
    )
    parser.add_argument(
        "--tree-embed-model",
        choices=("e5"),
        default="e5",
        help="Chi dung khi --tree-mode embedding.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate(
        test_path=args.test_path.resolve(),
        result_dir=args.result_dir.resolve(),
        experiment_name=str(args.experiment_name),
        k_min=int(args.k_min),
        k_max=int(args.k_max),
        tree_mode=str(args.tree_mode),
        tree_embed_model_name=str(args.tree_embed_model),
    )


if __name__ == "__main__":
    main()
