from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RESULT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = RESULT_DIR / "plots"
DATA_REUSED_PATH = RESULT_DIR / "data_reused.txt"

METRICS = ("recall", "precision", "f1", "f2")
COLORS = {
    "E5": "#1f77b4",
    "E5 + BGE": "#d62728",
    "E5 + LambdaMART": "#2ca02c",
}


def load_reused_data(path: Path) -> dict[str, dict]:
    lines = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip().rstrip(",")
        if not line:
            continue
        missing_closing_braces = line.count("{") - line.count("}")
        if missing_closing_braces > 0:
            line += "}" * missing_closing_braces
        lines.append(line)

    objects: list[dict] = [json.loads(line) for line in lines]

    if len(objects) < 2:
        raise ValueError("data_reused.txt must contain at least 2 JSON objects")

    lambdamart_result = next(
        item for item in objects if item.get("experiment") == "e5_vector_lambdamart_reranker"
    )
    bge_result = next(
        item for item in objects if item.get("experiment") == "e5_vector_bge_reranker"
    )

    return {
        "E5": {
            "evaluated_k": lambdamart_result["evaluated_k"],
            "metrics": {"retrieval": lambdamart_result["metrics"]["retrieval"]},
        },
        "E5 + BGE": {
            "evaluated_k": bge_result["evaluated_k"],
            "metrics": {"reranker": bge_result["metrics"]["reranker"]},
        },
        "E5 + LambdaMART": {
            "evaluated_k": lambdamart_result["evaluated_k"],
            "metrics": {"reranker": lambdamart_result["metrics"]["reranker"]},
        },
    }


def metric_series(result: dict, metric_name: str, stage: str) -> tuple[list[int], list[float]]:
    ks = result["evaluated_k"]
    stage_metrics = result["metrics"][stage]
    values = [float(stage_metrics[f"{metric_name}@{k}"]) for k in ks]
    return ks, values


def stage_for_label(label: str) -> str:
    return "retrieval" if label == "E5" else "reranker"


def plot_metric(metric_name: str, all_results: dict[str, dict]) -> Path:
    plt.figure(figsize=(9, 5.5))

    for label, result in all_results.items():
        stage = stage_for_label(label)
        ks, values = metric_series(result, metric_name, stage)
        plt.plot(
            ks,
            values,
            marker="o",
            linewidth=2,
            markersize=5,
            label=label,
            color=COLORS.get(label),
        )

    plt.title(f"{metric_name.upper()}@k Comparison")
    plt.xlabel("k")
    plt.ylabel(metric_name.upper())
    plt.xticks(ks)
    plt.ylim(0, 1.0)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{metric_name}_reranker_vs_e5_comparison.png"
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def plot_mrr(all_results: dict[str, dict]) -> Path:
    labels = list(all_results.keys())
    values = [
        float(result["metrics"][stage_for_label(label)]["mrr"])
        for label, result in all_results.items()
    ]
    colors = [COLORS.get(label) for label in labels]

    plt.figure(figsize=(7, 5))
    bars = plt.bar(labels, values, color=colors, width=0.6)
    plt.title("MRR Comparison")
    plt.ylabel("MRR")
    plt.ylim(0, 1.0)
    plt.grid(True, axis="y", linestyle="--", alpha=0.4)

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.015,
            f"{value:.4f}",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "mrr_reranker_vs_e5_comparison.png"
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def main() -> None:
    all_results = load_reused_data(DATA_REUSED_PATH)

    for metric_name in METRICS:
        output_path = plot_metric(metric_name, all_results)
        print(f"Saved: {output_path}")

    mrr_path = plot_mrr(all_results)
    print(f"Saved: {mrr_path}")


if __name__ == "__main__":
    main()
