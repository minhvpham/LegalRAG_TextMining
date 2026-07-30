from __future__ import annotations

import re


def simple_tokenize(text: object) -> list[str]:
    """Small dependency-free Vietnamese-friendly tokenizer for BM25."""
    return re.findall(r"\w+", str(text).lower(), flags=re.UNICODE)
