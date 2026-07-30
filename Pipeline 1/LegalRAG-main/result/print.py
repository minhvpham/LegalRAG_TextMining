from __future__ import annotations

import json
import sys
from pathlib import Path


RESULT_PATH = Path(__file__).resolve().parent / "e5_vector_bge_reranker_full_results.json"
MAX_CONTEXT_CHUNKS = 5


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def is_essay(question_type: str) -> bool:
    normalized = str(question_type).strip().lower()
    return normalized == "tự luận" or normalized == "tu luan"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    data = load_json(RESULT_PATH)
    detailed_results = data.get("answer_detailed_results", [])
    retrieval_per_question = data.get("retrieval_per_question", [])
    retrieval_by_question_id = {
        item.get("question_id"): item for item in retrieval_per_question
    }
    essays = [item for item in detailed_results if is_essay(item.get("question_type", ""))]

    print(f"Full result file: {RESULT_PATH}")
    print(f"So cau tu luan: {len(essays)}")
    print("=" * 100)

    for index, item in enumerate(essays, start=1):
        parsed = item.get("parsed_output", {})
        metrics = item.get("metrics", {})
        retrieval_info = retrieval_by_question_id.get(item.get("question_id"), {})
        final_stage = "reranker" if "reranker" in retrieval_info.get("stages", {}) else "retrieval"
        final_stage_info = retrieval_info.get("stages", {}).get(final_stage, {})
        retrieval_metrics = final_stage_info.get("metrics", {})
        recall = retrieval_metrics.get(f"recall@{MAX_CONTEXT_CHUNKS}")
        precision = retrieval_metrics.get(f"precision@{MAX_CONTEXT_CHUNKS}")
        print(f"Cau {index}")
        print(f"Question ID: {item.get('question_id', '')}")
        print(f"Cau hoi: {item.get('question', '').strip()}")
        print(f"Stage cuoi: {final_stage}")
        print(f"Recall@{MAX_CONTEXT_CHUNKS}: {recall}")
        print(f"Precision@{MAX_CONTEXT_CHUNKS}: {precision}")
        print(f"Tra loi: {parsed.get('answer', '')}")
        print(f"Citations: {parsed.get('citations', [])}")
        print(f"Reasoning: {parsed.get('reasoning', '')}")
        print(f"Metrics: {metrics}")
        print("-" * 100)


if __name__ == "__main__":
    main()
