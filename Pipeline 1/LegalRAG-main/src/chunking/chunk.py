from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Document:
    page_content: str
    metadata: dict


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
INPUT_PATH = DATA_DIR / "alqac25_law.json"
DOCS_CACHE_PATH = DATA_DIR / "alqac25_law_docs.json"
CHUNKS_CACHE_PATH = DATA_DIR / "alqac25_law_chunks.json"


def load_pro_legal_json(file_path: Path) -> list[Document]:
    with file_path.open("r", encoding="utf-8") as file_handle:
        data = json.load(file_handle)

    docs: list[Document] = []

    for law_book in data:
        article_id = law_book.get("id")
        articles = law_book.get("articles", [])

        for law in articles:
            text_id = law.get("id")
            text = law.get("text", "")

            metadata = {
                "article_id": article_id,
                "text_id": text_id,
                "source_file": file_path.name,
            }
            full_content = f"Luật: {article_id}\nĐiều {text_id}: {text}"

            docs.append(Document(page_content=full_content, metadata=metadata))

    return docs


def documents_to_json(docs: list[Document]) -> list[dict]:
    return [asdict(doc) for doc in docs]


def save_documents_cache(path: Path, docs: list[Document]) -> None:
    with path.open("w", encoding="utf-8") as file_handle:
        json.dump(documents_to_json(docs), file_handle, ensure_ascii=False, indent=2)


def load_documents_cache(path: Path) -> list[Document]:
    with path.open("r", encoding="utf-8") as file_handle:
        raw_docs = json.load(file_handle)

    return [
        Document(page_content=item["page_content"], metadata=item.get("metadata", {}))
        for item in raw_docs
    ]


def build_chunks(docs: list[Document]) -> list[Document]:
    chunk_size = 1000
    chunk_overlap = 200
    step = max(1, chunk_size - chunk_overlap)

    chunks: list[Document] = []
    for doc_index, doc in enumerate(docs):
        text = doc.page_content.strip()
        if not text:
            continue

        start_index = 0
        chunk_index = 0
        while start_index < len(text):
            end_index = min(start_index + chunk_size, len(text))
            chunk_text = text[start_index:end_index].strip()

            if chunk_text:
                chunk_metadata = dict(doc.metadata)
                chunk_metadata.update(
                    {
                        "source_doc_index": doc_index,
                        "chunk_index": chunk_index,
                        "start_index": start_index,
                        "chunk_size": chunk_size,
                        "chunk_overlap": chunk_overlap,
                    }
                )
                chunks.append(Document(page_content=chunk_text, metadata=chunk_metadata))

            if end_index >= len(text):
                break

            start_index += step
            chunk_index += 1

    return chunks


def save_chunks_cache(path: Path, chunks: list[Document]) -> None:
    with path.open("w", encoding="utf-8") as file_handle:
        json.dump(documents_to_json(chunks), file_handle, ensure_ascii=False, indent=2)


def load_or_build_cache(force_rebuild: bool = False) -> tuple[list[Document], list[Document]]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not force_rebuild and DOCS_CACHE_PATH.exists() and CHUNKS_CACHE_PATH.exists():
        docs = load_documents_cache(DOCS_CACHE_PATH)
        chunks = load_documents_cache(CHUNKS_CACHE_PATH)
        return docs, chunks

    docs = load_pro_legal_json(INPUT_PATH)
    chunks = build_chunks(docs)

    save_documents_cache(DOCS_CACHE_PATH, docs)
    save_chunks_cache(CHUNKS_CACHE_PATH, chunks)
    return docs, chunks


def main() -> None:
    docs, chunks = load_or_build_cache(force_rebuild=False)

    print(f"Đã nạp {len(docs)} điều luật từ {INPUT_PATH.name}.")
    if docs:
        print(f"Ví dụ metadata điều đầu tiên: {docs[0].metadata}")

    print(f"Đã tạo {len(chunks)} chunks.")
    print(f"Cache documents: {DOCS_CACHE_PATH}")
    print(f"Cache chunks: {CHUNKS_CACHE_PATH}")

    for idx, chunk in enumerate(chunks[:5], 1):
        print(f"\n--- Chunk {idx} ---")
        print("Metadata:", chunk.metadata)
        print("Length:", len(chunk.page_content))
        preview = chunk.page_content[:500]
        print(preview + ("..." if len(chunk.page_content) > 500 else ""))


if __name__ == "__main__":
    main()