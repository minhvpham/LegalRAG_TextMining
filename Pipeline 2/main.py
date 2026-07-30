from __future__ import annotations

import asyncio
import json
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent

from pipeline2.config import PipelineConfig
from pipeline2.data import load_law_corpus, load_train_questions
from pipeline2.pipeline import LegalQAPipeline


async def main() -> None:
    """Run the full train-set evaluation, equivalent to the notebook pipeline."""
    config = PipelineConfig.from_env(ROOT_DIR)

    output_dir = config.runtime.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading ALQAC 2025 data...")
    law_df = load_law_corpus(config.data.law_path)
    if config.runtime.max_law_articles:
        law_df = law_df.head(config.runtime.max_law_articles).copy()
        law_df["doc_id"] = range(len(law_df))
        law_df.index = range(len(law_df))
        print(f"Quick test mode: embedding only {len(law_df)} law articles.")
    questions = load_train_questions(config.data.train_path)
    print(f"Loaded {len(law_df)} law articles and {len(questions)} questions.")

    print("Initializing retrieval, reranking, and LLM models...")
    pipeline = LegalQAPipeline(law_df, config)
    pipeline.fit(load_generation=True, load_similarity_model=config.runtime.load_similarity_model)

    print("Running full evaluation...")
    report = await pipeline.evaluate(questions)

    report_path = output_dir / "evaluation_report.json"
    wrong_path = output_dir / "wrong_retrieval_cases.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    wrong_cases = [
        record
        for record in report["detailed_results"]
        if not record["retrieval_info"]["is_hit_top10"]
    ]
    wrong_path.write_text(json.dumps(wrong_cases, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print("=== KẾT QUẢ ĐÁNH GIÁ TỔNG THỂ ===")
    print("1. TASK 1: LEGAL DOCUMENT RETRIEVAL")
    retrieval = report["summary"]["retrieval_macro_metrics"]
    for k in (1, 3, 5, 10):
        print(
            f"   - Top {k:>2}: "
            f"P@{k}={retrieval.get(f'P@{k}', 0.0):.4f} | "
            f"R@{k}={retrieval.get(f'R@{k}', 0.0):.4f} | "
            f"F2@{k}={retrieval.get(f'F2@{k}', 0.0):.4f}"
        )

    generation = report["summary"]["generation_metrics"]
    print("\n2. TASK 2: GENERATION")
    print(f"   - Đúng/Sai Acc: {generation['dung_sai_acc']:.4f}")
    print(f"   - MCQ Acc     : {generation['mcq_acc']:.4f}")
    print(f"   - Tự luận Sim : {generation['tu_luan_sim']:.4f}")
    print("=" * 60)
    print(f"Saved report: {report_path}")
    print(f"Saved wrong retrieval cases: {wrong_path}")


if __name__ == "__main__":
    asyncio.run(main())
