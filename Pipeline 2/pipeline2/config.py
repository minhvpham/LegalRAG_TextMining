from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DataConfig:
    data_dir: Path = Path("data")
    law_csv: Path = Path("alqac25_law.csv")
    train_csv: Path = Path("final_alqac25_qa_train.csv")
    private_test_json: Path = Path("alqac25_private_test_task2.json")

    @property
    def law_path(self) -> Path:
        return self.data_dir / self.law_csv

    @property
    def train_path(self) -> Path:
        return self.data_dir / self.train_csv

    @property
    def private_test_path(self) -> Path:
        return self.data_dir / self.private_test_json


@dataclass
class ModelConfig:
    embedding_model: str = "AITeamVN/Vietnamese_Embedding"
    reranker_model: str = "AITeamVN/Vietnamese_Reranker"
    generative_reranker_model: str | None = "BAAI/bge-reranker-v2-gemma"
    similarity_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    device: str = "auto"
    embedding_batch_size: int = 16
    reranker_batch_size: int = 16
    generative_reranker_batch_size: int = 8
    max_seq_length: int = 2048
    use_fp16: bool = True
    use_faiss_gpu: bool = False


@dataclass
class RetrievalConfig:
    global_top_k: int = 20
    local_top_k: int = 20
    domain_top_k: int = 1
    use_global_semantic: bool = True
    rrf_k: int = 60
    rerank_candidates: int = 10
    rerank_top_k: int = 10
    final_top_k: int = 5
    neighbor_window_first: int = 3
    neighbor_window_others: int = 1
    use_llm_domain_classifier: bool = True
    use_reranker: bool = True
    use_generative_reranker: bool = True
    optimize_context: bool = False
    chunk_size: int = 900
    chunk_overlap: int = 120
    max_context_chunks: int = 8


@dataclass
class OpenAIConfig:
    model: str = "gpt-4o-mini"
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.0
    max_concurrency: int = 20


@dataclass
class RuntimeConfig:
    output_dir: Path = Path("outputs")
    load_similarity_model: bool = True
    max_law_articles: int | None = None


@dataclass
class PipelineConfig:
    data: DataConfig = field(default_factory=DataConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    openai: OpenAIConfig = field(default_factory=OpenAIConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    @classmethod
    def from_env(cls, project_root: str | Path = ".", env_file: str | Path = ".env") -> "PipelineConfig":
        project_root = Path(project_root)
        load_env_file(project_root / env_file)

        config = cls()
        config.data.data_dir = _path_env("DATA_DIR", config.data.data_dir, project_root)
        config.data.law_csv = Path(os.getenv("LAW_CSV", str(config.data.law_csv)))
        config.data.train_csv = Path(os.getenv("TRAIN_CSV", str(config.data.train_csv)))
        config.data.private_test_json = Path(os.getenv("PRIVATE_TEST_JSON", str(config.data.private_test_json)))

        config.models.embedding_model = os.getenv("EMBEDDING_MODEL", config.models.embedding_model)
        config.models.reranker_model = os.getenv("RERANKER_MODEL", config.models.reranker_model)
        gen_reranker = os.getenv("GENERATIVE_RERANKER_MODEL")
        if gen_reranker is not None:
            config.models.generative_reranker_model = gen_reranker.strip() or None
        config.models.similarity_model = os.getenv("SIMILARITY_MODEL", config.models.similarity_model)
        config.models.device = os.getenv("DEVICE", config.models.device)
        config.models.embedding_batch_size = _int_env("EMBEDDING_BATCH_SIZE", config.models.embedding_batch_size)
        config.models.reranker_batch_size = _int_env("RERANKER_BATCH_SIZE", config.models.reranker_batch_size)
        config.models.generative_reranker_batch_size = _int_env(
            "GENERATIVE_RERANKER_BATCH_SIZE",
            config.models.generative_reranker_batch_size,
        )
        config.models.max_seq_length = _int_env("MAX_SEQ_LENGTH", config.models.max_seq_length)
        config.models.use_fp16 = _bool_env("USE_FP16", config.models.use_fp16)
        config.models.use_faiss_gpu = _bool_env("USE_FAISS_GPU", config.models.use_faiss_gpu)

        config.retrieval.global_top_k = _int_env("GLOBAL_TOP_K", config.retrieval.global_top_k)
        config.retrieval.local_top_k = _int_env("LOCAL_TOP_K", config.retrieval.local_top_k)
        config.retrieval.domain_top_k = _int_env("DOMAIN_TOP_K", config.retrieval.domain_top_k)
        config.retrieval.use_global_semantic = _bool_env(
            "USE_GLOBAL_SEMANTIC",
            config.retrieval.use_global_semantic,
        )
        config.retrieval.rrf_k = _int_env("RRF_K", config.retrieval.rrf_k)
        config.retrieval.rerank_candidates = _int_env("RERANK_CANDIDATES", config.retrieval.rerank_candidates)
        config.retrieval.rerank_top_k = _int_env("RERANK_TOP_K", config.retrieval.rerank_top_k)
        config.retrieval.final_top_k = _int_env("FINAL_TOP_K", config.retrieval.final_top_k)
        config.retrieval.neighbor_window_first = _int_env(
            "NEIGHBOR_WINDOW_FIRST",
            config.retrieval.neighbor_window_first,
        )
        config.retrieval.neighbor_window_others = _int_env(
            "NEIGHBOR_WINDOW_OTHERS",
            config.retrieval.neighbor_window_others,
        )
        config.retrieval.use_llm_domain_classifier = _bool_env(
            "USE_LLM_DOMAIN_CLASSIFIER",
            config.retrieval.use_llm_domain_classifier,
        )
        config.retrieval.use_reranker = _bool_env("USE_RERANKER", config.retrieval.use_reranker)
        config.retrieval.use_generative_reranker = _bool_env(
            "USE_GENERATIVE_RERANKER",
            config.retrieval.use_generative_reranker,
        )
        config.retrieval.optimize_context = _bool_env("OPTIMIZE_CONTEXT", config.retrieval.optimize_context)
        config.retrieval.chunk_size = _int_env("CHUNK_SIZE", config.retrieval.chunk_size)
        config.retrieval.chunk_overlap = _int_env("CHUNK_OVERLAP", config.retrieval.chunk_overlap)
        config.retrieval.max_context_chunks = _int_env("MAX_CONTEXT_CHUNKS", config.retrieval.max_context_chunks)

        config.openai.model = os.getenv("OPENAI_MODEL", config.openai.model)
        config.openai.api_key_env = os.getenv("OPENAI_API_KEY_ENV", config.openai.api_key_env)
        config.openai.temperature = _float_env("OPENAI_TEMPERATURE", config.openai.temperature)
        config.openai.max_concurrency = _int_env("OPENAI_MAX_CONCURRENCY", config.openai.max_concurrency)

        config.runtime.output_dir = _path_env("OUTPUT_DIR", config.runtime.output_dir, project_root)
        config.runtime.load_similarity_model = _bool_env(
            "LOAD_SIMILARITY_MODEL",
            config.runtime.load_similarity_model,
        )
        config.runtime.max_law_articles = _optional_int_env("MAX_LAW_ARTICLES", config.runtime.max_law_articles)
        return config


def load_env_file(path: str | Path) -> None:
    path = Path(path)
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = _clean_env_value(value.strip())
        os.environ.setdefault(key, value)


def _clean_env_value(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _path_env(name: str, default: Path, project_root: Path) -> Path:
    value = os.getenv(name)
    path = Path(value) if value else default
    return path if path.is_absolute() else project_root / path


def _int_env(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value not in (None, "") else default


def _optional_int_env(name: str, default: int | None) -> int | None:
    value = os.getenv(name)
    return int(value) if value not in (None, "") else default


def _float_env(name: str, default: float) -> float:
    value = os.getenv(name)
    return float(value) if value not in (None, "") else default


def _bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value in (None, ""):
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}
