from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


RESULT_FILE = Path(__file__).with_name("e5_vector_bge_reranker_full_results.json")

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass


def load_result(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def normalize_question_type(value: Any) -> str:
    text = str(value or "").strip().lower()
    if "đúng/sai" in text or "dung/sai" in text:
        return "Đúng/Sai"
    if "trắc nghiệm" in text or "trac nghiem" in text:
        return "Trắc nghiệm"
    if "tự luận" in text or "tu luan" in text:
        return "Tự luận"
    return str(value or "Không rõ")


def print_overall_summary(data: dict[str, Any]) -> None:
    pipeline = data.get("pipeline", {})
    answer_metrics = data.get("answer_metrics", {})

    print("=== THONG KE KET QUA TRA LOI CAU HOI ===")
    print(f"File: {RESULT_FILE.name}")
    print(f"Experiment: {data.get('experiment')}")
    print(f"So cau hoi: {data.get('questions')}")
    print(f"Answering provider: {pipeline.get('answering_provider')}")
    print(f"Answering model: {pipeline.get('answering_model')}")
    print()

    dung_sai = answer_metrics.get("dung_sai", {})
    trac_nghiem = answer_metrics.get("trac_nghiem", {})
    overall_acc = answer_metrics.get("overall_classification_accuracy")

    print("=== METRIC TONG QUAN ===")
    if dung_sai:
        print(
            "Dung/Sai: "
            f"{dung_sai.get('correct', 0)}/{dung_sai.get('total', 0)} "
            f"({float(dung_sai.get('accuracy', 0)):.2%})"
        )
    if trac_nghiem:
        print(
            "Trac nghiem: "
            f"{trac_nghiem.get('correct', 0)}/{trac_nghiem.get('total', 0)} "
            f"({float(trac_nghiem.get('accuracy', 0)):.2%})"
        )
    if overall_acc is not None:
        print(f"Do chinh xac phan loai chung: {float(overall_acc):.2%}")
    print()


def print_detailed_summary(data: dict[str, Any]) -> None:
    details = data.get("answer_detailed_results", [])
    by_type = Counter()
    correct_by_type = Counter()
    wrong_cases: list[dict[str, Any]] = []
    no_grade_cases: list[dict[str, Any]] = []

    for item in details:
        question_type = normalize_question_type(item.get("question_type"))
        by_type[question_type] += 1

        metrics = item.get("metrics", {})
        is_correct = metrics.get("is_correct")
        if isinstance(is_correct, bool):
            if is_correct:
                correct_by_type[question_type] += 1
            else:
                wrong_cases.append(item)
        else:
            no_grade_cases.append(item)

    print("=== PHAN BO THEO LOAI CAU HOI ===")
    for question_type in ("Đúng/Sai", "Trắc nghiệm", "Tự luận"):
        total = by_type.get(question_type, 0)
        if total == 0:
            continue
        graded_correct = correct_by_type.get(question_type, 0)
        graded_total = sum(
            1
            for item in details
            if normalize_question_type(item.get("question_type")) == question_type
            and isinstance(item.get("metrics", {}).get("is_correct"), bool)
        )
        if graded_total > 0:
            print(f"{question_type}: {total} cau, cham duoc {graded_total} cau, dung {graded_correct} cau")
        else:
            print(f"{question_type}: {total} cau, chua co metric cham diem tu dong")
    print()

    print("=== CAU SAI CAN LUU Y ===")
    print(f"Tong so cau sai o cac loai co cham diem: {len(wrong_cases)}")
    for item in wrong_cases[:10]:
        metrics = item.get("metrics", {})
        print(f"- {item.get('question_id')} | {normalize_question_type(item.get('question_type'))}")
        print(f"  Cau hoi: {str(item.get('question', '')).strip()}")
        if "gold_verdict" in metrics or "pred_verdict" in metrics:
            print(f"  Gold verdict: {metrics.get('gold_verdict')} | Pred verdict: {metrics.get('pred_verdict')}")
        if "gold_option" in metrics or "pred_option" in metrics:
            print(f"  Gold option: {metrics.get('gold_option')} | Pred option: {metrics.get('pred_option')}")
    print()

    print("=== CAU TU LUAN / CHUA CHAM DIEM ===")
    print(f"So cau chua co metric dung/sai tu dong: {len(no_grade_cases)}")
    essay_count = sum(1 for item in no_grade_cases if normalize_question_type(item.get("question_type")) == "Tự luận")
    print(f"Trong do cau tu luan: {essay_count}")


def main() -> None:
    data = load_result(RESULT_FILE)
    print_overall_summary(data)
    print_detailed_summary(data)


if __name__ == "__main__":
    main()
