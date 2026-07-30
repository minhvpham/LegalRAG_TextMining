# Legal Retrieval and Reranking Experiments

This repository contains a set of text mining experiments for Vietnamese legal document retrieval, reranking, and answer generation on the ALQAC25-style data pipeline.

![Metric Comparison](result/plots/f1_comparison.png)

## Overview

The project explores multiple retrieval setups and compares them with reranking-based improvements:

- Vector retrieval with `llama_index`
- Tree and keyword retrieval baselines
- BGE CrossEncoder reranking
- LambdaMART reranking
- Optional answer generation with OpenAI models

## Repository Structure

```text
.
+-- src/                    # Core experiment code
|   +-- chunking/           # Chunk creation utilities
|   +-- indexing/           # Index building logic
|   +-- reranker/           # BGE and LambdaMART reranker code
|   +-- config.yaml         # Main evaluation configuration
|   +-- main.py             # Train and evaluate rerankers
|   +-- retrieval_experiment.py
|   +-- retrieval_experiment2.py
|   `-- full_experiment.py  # Retrieval + reranking + answer generation
+-- data/                   # Dataset, chunks, and saved experiment artifacts
+-- result/                 # Evaluation outputs and plots
+-- checkpoints/            # Local checkpoints generated during experiments
+-- requirements.txt
`-- .env.example
```

## Installation

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If you want to run the answer-generation stage with OpenAI, create a local `.env` file from `.env.example` and set `OPENAI_API_KEY`.

## Main Entry Points

Train and evaluate rerankers:

```bash
python src/main.py
```

Run retrieval evaluation without GPT answer generation:

```bash
python src/retrieval_experiment.py --config src/config.yaml
```

Run the full pipeline including answer generation:

```bash
python src/full_experiment.py --config src/config.yaml
```

Run tree and keyword retrieval baselines:

```bash
python src/retrieval_experiment2.py
```

## Configuration

The main pipeline configuration is defined in [`src/config.yaml`](src/config.yaml).

Current configuration includes:

- `embedding.model`: `intfloat/multilingual-e5-base`
- `index.path`: `data/indexes/vector_e5`
- `reranker.type`: cross-encoder
- `answering.model`: `gpt-4o-mini`

## Outputs

The repository already contains saved outputs such as:

- Comparison plots in `result/plots/`
- Helper scripts for result inspection in `result/`
- Saved training and evaluation JSON files in `data/`

These make it easier to inspect:

- Recall, precision, F1, and F2 across methods
- The effect of reranking on top-k retrieval quality
- Failure cases where gold articles are missing or top-1 is incorrect

## Notes

- Local secrets are excluded through `.gitignore`.
- If you plan to keep this repo public, continue avoiding API keys and other credentials in notebooks, configs, and commits.
