from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def normalize_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return " ".join(str(value).strip().split())


def normalize_choices(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return "\n".join(f"{key}. {text}" for key, text in sorted(value.items()))
    if pd.isna(value):
        return ""
    return str(value).strip()


def load_law_corpus(path: str | Path) -> pd.DataFrame:
    law_df = pd.read_csv(path)
    required = {"law_id", "article_id", "text"}
    missing = required - set(law_df.columns)
    if missing:
        raise ValueError(f"Law corpus is missing columns: {sorted(missing)}")

    law_df = law_df.copy()
    law_df["doc_id"] = law_df.index
    law_df["law_id"] = law_df["law_id"].map(normalize_text)
    law_df["article_id"] = law_df["article_id"].map(normalize_text)
    law_df["text"] = law_df["text"].fillna("").astype(str)
    law_df["full_title"] = law_df["law_id"] + " - Điều " + law_df["article_id"].astype(str)
    return law_df


def load_train_questions(path: str | Path) -> list[dict[str, Any]]:
    df = pd.read_csv(path)
    items: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        items.append(
            {
                "question_id": normalize_text(row.get("question_id", "")),
                "question_type": normalize_text(row.get("question_type", "")),
                "text": normalize_text(row.get("text", "")),
                "choices": normalize_choices(row.get("choices", "")),
                "answer": normalize_text(row.get("answer", "")),
                "expected_articles": parse_relevant_articles(row.get("relevant_articles", "")),
            }
        )
    return items


def load_private_questions(path: str | Path) -> list[dict[str, Any]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = raw.get("value", raw) if isinstance(raw, dict) else raw
    items: list[dict[str, Any]] = []
    for row in rows:
        expected = [
            f"{normalize_text(article.get('law_id'))}_{normalize_text(article.get('article_id'))}"
            for article in row.get("relevant_articles", [])
        ]
        items.append(
            {
                "question_id": normalize_text(row.get("question_id", "")),
                "question_type": normalize_text(row.get("question_type", "")),
                "text": normalize_text(row.get("text", "")),
                "choices": normalize_choices(row.get("choices", "")),
                "answer": normalize_text(row.get("answer", "")),
                "expected_articles": expected,
            }
        )
    return items


def parse_relevant_articles(value: Any) -> list[str]:
    """Parse strings such as 'Luật A (Điều 1); Luật B (Điều 2)'."""
    import re

    if value is None or pd.isna(value) or not str(value).strip():
        return []
    articles = []
    for law, article in re.findall(r"(.*?)\s*\(Điều\s*(.*?)\)", str(value)):
        articles.append(f"{law.strip()}_{article.strip()}")
    return articles
