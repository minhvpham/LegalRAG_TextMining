from __future__ import annotations

from typing import Any

import pandas as pd

from pipeline2.config import PipelineConfig
from pipeline2.evaluation import (
    article_ids_from_indices,
    calculate_metrics_at_k,
    normalize_option,
    normalize_tf_answer,
    semantic_similarity,
    summarize_results,
)
from pipeline2.llm import OpenAILegalClient
from pipeline2.retrieval import (
    BM25Retriever,
    CrossEncoderReranker,
    DenseRetriever,
    expand_neighboring_articles,
    reciprocal_rank_fusion,
)


class LegalQAPipeline:
    def __init__(self, law_df: pd.DataFrame, config: PipelineConfig | None = None) -> None:
        self.law_df = law_df
        self.config = config or PipelineConfig()
        self.unique_laws = law_df["law_id"].unique().tolist()
        self.bm25: BM25Retriever | None = None
        self.dense: DenseRetriever | None = None
        self.reranker: CrossEncoderReranker | None = None
        self.gen_reranker: CrossEncoderReranker | None = None
        self.llm: OpenAILegalClient | None = None
        self.similarity_model = None

    def fit(self, load_generation: bool = True, load_similarity_model: bool = False) -> None:
        cfg = self.config
        self.bm25 = BM25Retriever(self.law_df)
        self.dense = DenseRetriever(
            self.law_df,
            model_name=cfg.models.embedding_model,
            device=cfg.models.device,
            batch_size=cfg.models.embedding_batch_size,
            max_seq_length=cfg.models.max_seq_length,
            use_fp16=cfg.models.use_fp16,
            use_faiss_gpu=cfg.models.use_faiss_gpu,
        )
        if cfg.retrieval.use_reranker:
            self.reranker = CrossEncoderReranker(
                cfg.models.reranker_model,
                device=cfg.models.device,
                batch_size=cfg.models.reranker_batch_size,
                use_fp16=cfg.models.use_fp16,
            )
        if cfg.retrieval.use_generative_reranker and cfg.models.generative_reranker_model:
            self.gen_reranker = CrossEncoderReranker(
                cfg.models.generative_reranker_model,
                device=cfg.models.device,
                batch_size=cfg.models.generative_reranker_batch_size,
                use_fp16=cfg.models.use_fp16,
                trust_remote_code=True,
            )
        if load_generation or cfg.retrieval.use_llm_domain_classifier:
            self.llm = OpenAILegalClient(
                cfg.openai.model,
                cfg.openai.api_key_env,
                cfg.openai.temperature,
                cfg.openai.max_concurrency,
            )
        if load_similarity_model:
            from sentence_transformers import SentenceTransformer

            self.similarity_model = SentenceTransformer(cfg.models.similarity_model, device=_resolve_device(cfg.models.device))

    def retrieve(self, query: str, predicted_laws: list[str] | None = None) -> list[int]:
        self._require_retrievers()
        cfg = self.config.retrieval
        if predicted_laws is None:
            predicted_laws = []

        global_lexical = self.bm25.search(query, cfg.global_top_k)
        local_semantic = self.dense.search_within_laws(query, predicted_laws, cfg.local_top_k)
        rankings = [global_lexical, local_semantic]
        if cfg.use_global_semantic:
            rankings.append(self.dense.search(query, cfg.global_top_k))
        fused = reciprocal_rank_fusion(rankings, cfg.rrf_k)
        if self.reranker is not None:
            top_reranked = self.reranker.rerank(query, self.law_df, fused[: cfg.rerank_candidates], cfg.rerank_top_k)
        else:
            top_reranked = fused[: cfg.rerank_top_k]
        expanded = expand_neighboring_articles(
            top_reranked,
            self.law_df,
            window_first=cfg.neighbor_window_first,
            window_others=cfg.neighbor_window_others,
        )
        if self.gen_reranker is not None:
            return self.gen_reranker.rerank(query, self.law_df, expanded, cfg.final_top_k)
        return expanded[: cfg.final_top_k]

    async def classify_domain(self, query: str) -> list[str]:
        if self.llm is None:
            return []
        return await self.llm.classify_domain(query, self.unique_laws, self.config.retrieval.domain_top_k)

    def build_context(self, indices: list[int]) -> str:
        if self.config.retrieval.optimize_context:
            return self._build_optimized_context(indices)

        contexts = []
        for idx in sorted(indices):
            row = self.law_df.iloc[idx]
            contexts.append(f"[{row['full_title']}]:\n{row['text']}")
        return "\n\n".join(contexts)

    def _build_optimized_context(self, indices: list[int]) -> str:
        chunks = []
        for idx in sorted(indices):
            row = self.law_df.iloc[idx]
            for chunk in _recursive_chunks(
                str(row["text"]),
                chunk_size=self.config.retrieval.chunk_size,
                overlap=self.config.retrieval.chunk_overlap,
            ):
                chunks.append((idx, row["full_title"], chunk))

        if self.gen_reranker is not None and chunks:
            query = getattr(self, "_current_query_for_context", "")
            chunk_df = pd.DataFrame(
                {
                    "text": [chunk for _, _, chunk in chunks],
                    "full_title": [title for _, title, _ in chunks],
                    "law_id": [self.law_df.iloc[idx]["law_id"] for idx, _, _ in chunks],
                }
            )
            ranked_chunk_ids = self.gen_reranker.rerank(
                query,
                chunk_df,
                list(range(len(chunks))),
                self.config.retrieval.max_context_chunks,
            )
            selected = [chunks[i] for i in sorted(ranked_chunk_ids)]
        else:
            selected = chunks[: self.config.retrieval.max_context_chunks]

        return "\n\n".join(f"[{title}]:\n{chunk}" for _, title, chunk in selected)

    async def answer_one(self, item: dict[str, Any]) -> dict[str, Any]:
        predicted_laws = await self.classify_domain(item["text"]) if self.config.retrieval.use_llm_domain_classifier else []
        final_indices = self.retrieve(item["text"], predicted_laws)
        self._current_query_for_context = item["text"]
        context = self.build_context(final_indices)
        self._current_query_for_context = ""
        answer = await self.llm.generate_answer(item["text"], item["question_type"], item.get("choices", ""), context) if self.llm else ""
        return {
            "question_id": item.get("question_id", ""),
            "question_type": item.get("question_type", ""),
            "question": item.get("text", ""),
            "model_output": answer,
            "final_indices": final_indices,
            "retrieved_articles": article_ids_from_indices(self.law_df, final_indices),
            "predicted_laws": predicted_laws,
            "context_used": context,
        }

    async def evaluate(self, items: list[dict[str, Any]], limit: int | None = None) -> dict[str, Any]:
        rows = items[:limit] if limit else items
        if self.config.retrieval.use_llm_domain_classifier and self.llm is not None:
            predicted_laws_by_item = await self.llm.classify_domains(
                [item["text"] for item in rows],
                self.unique_laws,
                self.config.retrieval.domain_top_k,
            )
        else:
            predicted_laws_by_item = [[] for _ in rows]

        retrieval_results = []
        answer_requests = []
        for item, predicted_laws in zip(rows, predicted_laws_by_item):
            final_indices = self.retrieve(item["text"], predicted_laws)
            self._current_query_for_context = item["text"]
            context = self.build_context(final_indices)
            self._current_query_for_context = ""
            retrieval_results.append(
                {
                    "final_indices": final_indices,
                    "retrieved_articles": article_ids_from_indices(self.law_df, final_indices),
                    "predicted_laws": predicted_laws,
                    "context_used": context,
                }
            )
            answer_requests.append((item["text"], item["question_type"], item.get("choices", ""), context))

        outputs = await self.llm.generate_answers(answer_requests) if self.llm else ["" for _ in rows]

        detailed = []
        for item, result, output in zip(rows, retrieval_results, outputs):
            retrieved_ids = result["retrieved_articles"]
            expected = item.get("expected_articles", [])
            metrics_at_k = calculate_metrics_at_k(retrieved_ids, expected)

            gen_metrics: dict[str, float] = {}
            if item["question_type"] == "Đúng/Sai":
                gen_metrics["accuracy"] = float(normalize_tf_answer(output) == normalize_tf_answer(item.get("answer", "")))
            elif item["question_type"] == "Trắc nghiệm":
                gen_metrics["accuracy"] = float(normalize_option(output) == normalize_option(item.get("answer", "")))
            else:
                gen_metrics["semantic_similarity"] = semantic_similarity(item.get("answer", ""), output, self.similarity_model)

            detailed.append(
                {
                    "question_id": item.get("question_id", ""),
                    "question_type": item.get("question_type", ""),
                    "question": item.get("text", ""),
                    "gold_answer": item.get("answer", ""),
                    "model_output": output,
                    "retrieval_info": {
                        "predicted_laws_by_llm": result["predicted_laws"],
                        "expected_articles": expected,
                        "retrieved_articles": retrieved_ids,
                        "is_hit_top10": any(article in retrieved_ids[:10] for article in expected),
                        "metrics_at_k": metrics_at_k or {},
                    },
                    "context_used": result["context_used"],
                    "generation_metrics": gen_metrics,
                }
            )
        return {"summary": summarize_results(detailed), "detailed_results": detailed}

    def _require_retrievers(self) -> None:
        if self.bm25 is None or self.dense is None:
            raise RuntimeError("Call fit() before retrieval.")


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _recursive_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    separators = ["\n\n", "\n", ". ", "; ", ", ", " "]
    chunks = _split_by_separators(text, separators, chunk_size)
    if overlap <= 0 or len(chunks) <= 1:
        return chunks

    overlapped = []
    previous_tail = ""
    for chunk in chunks:
        merged = f"{previous_tail} {chunk}".strip() if previous_tail else chunk
        overlapped.append(merged)
        previous_tail = chunk[-overlap:]
    return overlapped


def _split_by_separators(text: str, separators: list[str], chunk_size: int) -> list[str]:
    text = " ".join(str(text).split())
    if len(text) <= chunk_size:
        return [text] if text else []
    if not separators:
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    separator = separators[0]
    parts = text.split(separator)
    chunks: list[str] = []
    current = ""
    for part in parts:
        candidate = f"{current}{separator}{part}".strip() if current else part.strip()
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            chunks.append(current)
        if len(part) > chunk_size:
            chunks.extend(_split_by_separators(part, separators[1:], chunk_size))
            current = ""
        else:
            current = part.strip()
    if current:
        chunks.append(current)
    return chunks
