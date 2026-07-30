from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from pipeline2.config import PipelineConfig
from pipeline2.data import load_law_corpus, load_private_questions, load_train_questions
from pipeline2.pipeline import LegalQAPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the ALQAC 2025 legal QA pipeline.")
    parser.add_argument("--data-dir", default="data", help="Folder containing ALQAC csv/json files.")
    parser.add_argument("--mode", choices=["sample", "evaluate", "predict-private"], default="sample")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of questions for quick runs.")
    parser.add_argument("--sample-index", type=int, default=0, help="Question index used by sample mode.")
    parser.add_argument("--output-dir", default="outputs", help="Folder for JSON outputs.")
    parser.add_argument("--no-llm-domain", action="store_true", help="Disable LLM domain classification.")
    parser.add_argument("--no-reranker", action="store_true", help="Disable cross-encoder reranking for quick pipeline tests.")
    parser.add_argument("--no-gen-reranker", action="store_true", help="Disable BGE-Gemma generative reranker.")
    parser.add_argument("--no-global-semantic", action="store_true", help="Disable global dense retrieval.")
    parser.add_argument("--domain-top-k", type=int, default=1, help="Number of law domains predicted by the classifier.")
    parser.add_argument("--optimize-context", action="store_true", help="Chunk and rerank context before answer generation.")
    parser.add_argument("--max-law-articles", type=int, default=None, help="Only load/embed the first N law articles for quick pipeline tests.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU.")
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    config = PipelineConfig.from_env(Path.cwd())
    config.data.data_dir = Path(args.data_dir)
    config.retrieval.use_llm_domain_classifier = not args.no_llm_domain
    config.retrieval.use_reranker = not args.no_reranker
    config.retrieval.use_generative_reranker = not args.no_gen_reranker
    config.retrieval.use_global_semantic = not args.no_global_semantic
    config.retrieval.domain_top_k = args.domain_top_k
    config.retrieval.optimize_context = args.optimize_context
    if args.max_law_articles is not None:
        config.runtime.max_law_articles = args.max_law_articles
    if args.cpu:
        config.models.device = "cpu"
        config.models.use_fp16 = False

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    law_df = load_law_corpus(config.data.law_path)
    if config.runtime.max_law_articles:
        law_df = law_df.head(config.runtime.max_law_articles).copy()
        law_df["doc_id"] = range(len(law_df))
        law_df.index = range(len(law_df))
        print(f"Quick test mode: embedding only {len(law_df)} law articles.")
    pipeline = LegalQAPipeline(law_df, config)
    pipeline.fit(load_generation=True, load_similarity_model=args.mode == "evaluate")

    if args.mode == "sample":
        questions = load_train_questions(config.data.train_path)
        item = questions[args.sample_index]
        result = await pipeline.answer_one(item)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    if args.mode == "evaluate":
        questions = load_train_questions(config.data.train_path)
        report = await pipeline.evaluate(questions, limit=args.limit)
        (output_dir / "evaluation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        wrong = [r for r in report["detailed_results"] if not r["retrieval_info"]["is_hit_top10"]]
        (output_dir / "wrong_retrieval_cases.json").write_text(json.dumps(wrong, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
        return

    questions = load_private_questions(config.data.private_test_path)
    rows = questions[: args.limit] if args.limit else questions
    predictions = [await pipeline.answer_one(item) for item in rows]
    (output_dir / "private_predictions.json").write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(predictions)} predictions to {output_dir / 'private_predictions.json'}")


if __name__ == "__main__":
    asyncio.run(main())
