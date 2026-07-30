"""Split ALQAC train data, then train/evaluate two independent rerankers."""

from __future__ import annotations

import argparse
from pathlib import Path

from reranker.rerank import (
    DATA_DIR,
    DEFAULT_CHUNKS_PATH,
    CandidateRetriever,
    evaluate_bge,
    evaluate_lambdamart,
    load_json,
    summarize_results,
    train_bge,
    train_lambdamart,
    write_json,
)


DEFAULT_TRAIN_PATH = DATA_DIR / "alqac25_train.json"


def split_every_fifth(items: list[dict]) -> tuple[list[dict], list[dict]]:
    """Put the fifth item of every consecutive group of five in test."""
    train, test = [], []
    for index, item in enumerate(items):
        (test if index % 5 == 4 else train).append(item)
    return train, test


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-path", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--chunks-path", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--model", choices=("bge", "lambdamart", "all"), default="all")
    parser.add_argument("--candidate-top-k", type=int, default=50)
    parser.add_argument("--bge-train-top-k", type=int, default=20)
    parser.add_argument("--bge-model", default="BAAI/bge-reranker-base")
    parser.add_argument("--bge-epochs", type=int, default=2)
    parser.add_argument("--bge-batch-size", type=int, default=2)
    parser.add_argument("--bge-max-length", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions = load_json(args.train_path)
    chunks = load_json(args.chunks_path)
    train_questions, test_questions = split_every_fifth(questions)
    write_json(DATA_DIR / "reranker_train_80.json", train_questions)
    write_json(DATA_DIR / "reranker_test_20.json", test_questions)
    print(f"Split: {len(train_questions)} train / {len(test_questions)} test")

    retriever = CandidateRetriever(chunks)
    if args.model in ("bge", "all"):
        print("Training BGE reranker...")
        bge = train_bge(
            train_questions, chunks, retriever,
            model_dir=DATA_DIR / "models" / "bge_reranker",
            model_name=args.bge_model,
            top_k=args.bge_train_top_k,
            epochs=args.bge_epochs,
            batch_size=args.bge_batch_size,
            max_length=args.bge_max_length,
        )
        bge_results = evaluate_bge(
            bge, test_questions, chunks, retriever, args.candidate_top_k
        )
        write_json(DATA_DIR / "bge_reranker_results.json", {
            "metrics": summarize_results(bge_results), "results": bge_results
        })
        print("BGE:", summarize_results(bge_results))

    if args.model in ("lambdamart", "all"):
        print("Training LambdaMART...")
        lambdamart, features = train_lambdamart(
            train_questions, chunks, retriever,
            model_path=DATA_DIR / "models" / "lambdamart.txt",
            top_k=args.candidate_top_k,
        )
        lm_results = evaluate_lambdamart(
            lambdamart, features, test_questions, chunks, retriever, args.candidate_top_k
        )
        write_json(DATA_DIR / "lambdamart_results.json", {
            "metrics": summarize_results(lm_results), "results": lm_results
        })
        print("LambdaMART:", summarize_results(lm_results))


if __name__ == "__main__":
    main()
