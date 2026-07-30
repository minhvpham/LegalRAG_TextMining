from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RESULT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = RESULT_DIR / "plots"

EXPERIMENT_FILES = {
    "OpenAI": RESULT_DIR / "openai_vector_similarity_results.json",
    "E5": RESULT_DIR / "e5_vector_similarity_results.json",
    "SBERT": RESULT_DIR / "baseline_sbert_vector_similarity_results.json",
}

METRICS = ("recall", "precision", "f1", "f2")
COLORS = {
    "OpenAI": "#1f77b4",
    "E5": "#d62728",
    "SBERT": "#2ca02c",
}


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def metric_series(result: dict, metric_name: str) -> tuple[list[int], list[float]]:
    ks = result["evaluated_k"]
    retrieval_metrics = result["metrics"]["retrieval"]
    values = [float(retrieval_metrics[f"{metric_name}@{k}"]) for k in ks]
    return ks, values


def plot_metric(metric_name: str, all_results: dict[str, dict]) -> Path:
    plt.figure(figsize=(9, 5.5))

    for label, result in all_results.items():
        ks, values = metric_series(result, metric_name)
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
    output_path = OUTPUT_DIR / f"{metric_name}_comparison.png"
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def main() -> None:
    all_results = {label: load_json(path) for label, path in EXPERIMENT_FILES.items()}

    for metric_name in METRICS:
        output_path = plot_metric(metric_name, all_results)
        print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
