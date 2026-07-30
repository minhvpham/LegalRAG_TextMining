"""Tao va luu cac LlamaIndex index tu file ``*_docs.json`` trong data/."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Callable

try:
    from llama_index.core import (
        Document,
        SimpleKeywordTableIndex,
        StorageContext,
        TreeIndex,
        VectorStoreIndex,
    )
    from llama_index.core.data_structs.data_structs import IndexGraph
    from llama_index.core.schema import TextNode
except ImportError as exc:  # pragma: no cover - phu thuoc moi truong chay
    raise ImportError(
        "Chua cai LlamaIndex. Hay chay: pip install llama-index"
    ) from exc


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DOCS_PATH = DATA_DIR / "alqac25_law_docs.json"
INDEX_ROOT = DATA_DIR / "indexes"
ENV_PATH = PROJECT_ROOT / ".env"
CLAUSE_START_PATTERN = re.compile(r"(?m)^\s*\d+\.\s+")
SENTENCE_END_PATTERN = re.compile(r"^(.+?[.!?](?=\s|$))")
VECTOR_INDEX_PATHS = {
    "e5": INDEX_ROOT / "vector_e5",
    # "bge": INDEX_ROOT / "vector_bge",
    "sbert": INDEX_ROOT / "vector_sbert",
    "openai": INDEX_ROOT / "vector_openai",
}


def load_openai_api_key(env_path: Path = ENV_PATH) -> None:
    """Nap OPENAI_API_KEY tu file .env, neu bien moi truong chua duoc dat."""
    if os.environ.get("OPENAI_API_KEY") or not env_path.exists():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", maxsplit=1)
        if name.strip() == "OPENAI_API_KEY" and value.strip():
            os.environ["OPENAI_API_KEY"] = value.strip().strip('"').strip("'")
            return


def load_documents(docs_path: Path) -> list[Document]:
    """Doc cache JSON do ``src/chunking/chunk.py`` tao va doi sang LlamaIndex Document."""
    with docs_path.open("r", encoding="utf-8") as file_handle:
        raw_documents: list[dict[str, Any]] = json.load(file_handle)

    documents: list[Document] = []
    for item in raw_documents:
        content = item.get("page_content", "").strip()
        if not content:
            continue
        documents.append(
            Document(text=content, metadata=item.get("metadata", {}))
        )
    return documents


def prepare_index_directory(path: Path, force: bool) -> None:
    """Tao thu muc luu index, tranh ghi de index cu khi chua co --force."""
    if path.exists():
        if not force:
            raise FileExistsError(
                f"{path} da ton tai. Dung --force de tao lai index nay."
            )
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def persist_index(index: Any, path: Path, force: bool) -> Path:
    print(f"Dang luu index vao: {path}")
    prepare_index_directory(path, force)
    index.storage_context.persist(persist_dir=str(path))
    print(f"Da luu index: {path}")
    return path


def ensure_output_directories_available(force: bool) -> None:
    """Kiem tra truoc khi bat dau tao embedding/tom tat ton nhieu tai nguyen."""
    if force:
        return

    existing_paths = [
        path
        for path in (
            *VECTOR_INDEX_PATHS.values(),
            INDEX_ROOT / "tree",
            INDEX_ROOT / "keyword",
        )
        if path.exists()
    ]
    if existing_paths:
        paths = ", ".join(str(path) for path in existing_paths)
        raise FileExistsError(f"Index da ton tai: {paths}. Dung --force de tao lai.")


def get_local_embedding_device() -> str:
    """Dung CUDA neu PyTorch nhan duoc GPU; neu khong thi dung CPU."""
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_embedding_factories() -> dict[str, Callable[[], Any]]:
    """Tra ve factory de chi nap tung local model khi den luot index cua no."""
    from llama_index.embeddings.openai import OpenAIEmbedding

    try:
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    except ImportError as exc:
        raise ImportError(
            "Thieu embedding local. Hay chay: "
            "pip install llama-index-embeddings-huggingface"
        ) from exc

    device = get_local_embedding_device()
    return {
        "openai": lambda: OpenAIEmbedding(
            model="text-embedding-3-small", embed_batch_size=100
        ),
        "bge": lambda: HuggingFaceEmbedding(
            model_name="BAAI/bge-m3", device=device, embed_batch_size=32
        ),
        "e5": lambda: HuggingFaceEmbedding(
            model_name="intfloat/multilingual-e5-base", device=device, embed_batch_size=64
        ),
        "sbert": lambda: HuggingFaceEmbedding(
            model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            device=device,
            embed_batch_size=128,
        ),
    }


def first_sentence_or_128_words(text: str) -> str:
    """Lay cau dau tien, va gioi han toi da 128 tu de lam summary co dinh."""
    normalized_text = " ".join(text.split())
    sentence_match = SENTENCE_END_PATTERN.match(normalized_text)
    summary = sentence_match.group(1) if sentence_match else normalized_text
    words = summary.split()
    if len(words) > 128:
        return " ".join(words[:128]) + "..."
    return summary


def split_article_content(content: str) -> tuple[str, str]:
    """Tach tieu de Dieu va phan noi dung cua document."""
    lines = content.strip().splitlines()
    if len(lines) >= 2 and lines[0].startswith("Luật:") and lines[1].startswith("Điều "):
        return lines[1].strip(), "\n".join(lines[2:]).strip()
    return "", content.strip()


def split_clauses(content: str) -> list[str]:
    """Chia noi dung Dieu theo cac khoan danh so 1., 2., 3. ..."""
    matches = list(CLAUSE_START_PATTERN.finditer(content))
    if not matches:
        return [content] if content else []

    clauses: list[str] = []
    introduction = content[: matches[0].start()].strip()
    if introduction:
        clauses.append(introduction)
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(content)
        clause = content[match.start() : end].strip()
        if clause:
            clauses.append(clause)
    return clauses


def build_structured_tree_index(documents: list[Document]) -> TreeIndex:
    """Tao TreeIndex 3 tang co summary xac dinh, khong goi LLM.

    Tang 1 la ten bo luat; tang 2 la cau dau (toi da 128 tu) cua Dieu;
    tang 3 la noi dung tung khoan cua Dieu, neu Dieu co cac khoan danh so.
    """
    storage_context = StorageContext.from_defaults()
    index_graph = IndexGraph()
    all_nodes: list[TextNode] = []
    law_nodes: dict[str, TextNode] = {}

    for article_number, document in enumerate(documents, start=1):
        law_name = str(document.metadata.get("article_id", "Van ban phap luat")).strip()
        if law_name not in law_nodes:
            law_node = TextNode(
                text=law_name,
                id_=f"law-{len(law_nodes) + 1}",
                metadata={"tree_level": 1, "law_name": law_name},
            )
            law_nodes[law_name] = law_node
            all_nodes.append(law_node)
            index_graph.insert_under_parent(law_node, parent_node=None)

        article_title, article_content = split_article_content(document.text)
        article_summary = first_sentence_or_128_words(article_content)
        if not article_summary:
            article_summary = article_title or f"Dieu {document.metadata.get('text_id', article_number)}"

        article_node = TextNode(
            text=article_summary,
            id_=f"article-summary-{article_number}",
            metadata={
                **document.metadata,
                "tree_level": 2,
                "article_title": article_title,
                "summary": article_summary,
            },
        )
        all_nodes.append(article_node)
        index_graph.insert_under_parent(article_node, law_nodes[law_name])

        for clause_number, clause in enumerate(split_clauses(article_content), start=1):
            clause_node = TextNode(
                text=clause,
                id_=f"article-content-{article_number}-{clause_number}",
                metadata={
                    **document.metadata,
                    "tree_level": 3,
                    "article_title": article_title,
                    "clause_number": clause_number,
                },
            )
            all_nodes.append(clause_node)
            index_graph.insert_under_parent(clause_node, article_node)

    storage_context.docstore.add_documents(all_nodes)
    return TreeIndex(
        index_struct=index_graph,
        storage_context=storage_context,
        build_tree=False,
    )


def build_indexes(docs_path: Path = DEFAULT_DOCS_PATH, force: bool = False) -> dict[str, Path]:
    """Tao va persist 4 vector index, keyword index va tree index trong ``data/indexes``.

    - ``vector_openai``: OpenAI ``text-embedding-3-small``.
    - ``vector_bge``: BAAI ``bge-m3`` chay local.
    - ``vector_e5``: ``multilingual-e5-base`` chay local.
    - ``vector_sbert``: SBERT multilingual MiniLM chay local.
    - ``tree``: cau truc cay 3 tang theo bo luat, Dieu va khoan (khong goi LLM).
    - ``keyword``: bang tu khoa don gian, khong can LLM de trich xuat keyword.
    """
    if not docs_path.exists():
        raise FileNotFoundError(f"Khong tim thay file documents: {docs_path}")

    print(f"Dang doc documents tu: {docs_path}")
    documents = load_documents(docs_path)
    if not documents:
        raise ValueError(f"{docs_path} khong chua document hop le.")
    print(f"Da tai {len(documents)} documents.")

    INDEX_ROOT.mkdir(parents=True, exist_ok=True)
    ensure_output_directories_available(force)

    paths: dict[str, Path] = {}
    embedding_factories = get_embedding_factories()
    print(f"BGE, E5 va SBERT se chay tren: {get_local_embedding_device()}")

    for model_name, index_path in VECTOR_INDEX_PATHS.items():
        print(f"Dang nap embedding model: {model_name}...")
        embed_model = embedding_factories[model_name]()
        print(f"Dang tao vector index ({model_name})...")
        vector_index = VectorStoreIndex.from_documents(
            documents,
            embed_model=embed_model,
            show_progress=True,
        )
        print(f"Da tao vector index ({model_name}).")
        paths[f"vector_{model_name}"] = persist_index(
            vector_index, index_path, force
        )

    print("Dang tao keyword index...")
    keyword_index = SimpleKeywordTableIndex.from_documents(documents)
    print("Da tao keyword index.")
    paths["keyword"] = persist_index(keyword_index, INDEX_ROOT / "keyword", force)

    print("Dang tao tree index...")
    tree_index = build_structured_tree_index(documents)
    print("Da tao tree index.")
    paths["tree"] = persist_index(tree_index, INDEX_ROOT / "tree", force)


    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tao LlamaIndex vector, tree va keyword tu file *_docs.json."
    )
    parser.add_argument(
        "--docs-path",
        type=Path,
        default=DEFAULT_DOCS_PATH,
        help=f"File documents JSON (mac dinh: {DEFAULT_DOCS_PATH})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Xoa va tao lai cac thu muc index da ton tai.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_openai_api_key()
    paths = build_indexes(args.docs_path, force=args.force)
    print(f"Da tao {len(paths)} index tu: {args.docs_path}")
    for index_name, path in paths.items():
        print(f"- {index_name}: {path}")


if __name__ == "__main__":
    main()
