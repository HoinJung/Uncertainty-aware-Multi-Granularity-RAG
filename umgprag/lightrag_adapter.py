from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .data import item_text_for_embedding
from .indexes import DenseEncoder, load_canonical_items, safe_slug


def dense_embedding_dim(dense_model: str) -> int:
    dims = {
        "bert": 768,
        "bge-m3": 1024,
        "qwen": 2560,
        "deberta-v3": 768,
        "deberta-v3-base": 768,
    }
    return dims.get(dense_model, 1024)


def lightrag_workspace(root: str | Path, dataset: str, dense_model: str, dense_pooling: str) -> Path:
    return Path(root) / dataset / f"{safe_slug(dense_model)}_pool-{safe_slug(dense_pooling)}"


def lightrag_marker_path(workspace: str | Path) -> Path:
    return Path(workspace) / "umgprag_lightrag_index.json"


def item_id(item: dict, fallback: int) -> str:
    raw = item.get("doc_id") or item.get("id") or item.get("chunk_id") or fallback
    return str(raw)


def item_text(item: dict) -> str:
    return item_text_for_embedding(item)


@dataclass
class LightRAGConfig:
    dataset: str
    dense_model: str
    dense_pooling: str = "auto"
    cache_dir: str | Path = "database_cache"
    working_root: str | Path = "results/lightrag_db"
    device: str = "auto"
    dense_batch_size: int = 16
    llm_model: str = "Qwen/Qwen2.5-3B-Instruct"
    mode: str = "hybrid"
    topk: int = 5
    context_budget_tokens: int = 900
    max_docs: int | None = None

    @property
    def workspace(self) -> Path:
        return lightrag_workspace(self.working_root, self.dataset, self.dense_model, self.dense_pooling)


class LightRAGRunner:
    def __init__(self, config: LightRAGConfig):
        self.config = config
        self._encoder: DenseEncoder | None = None
        self._rag = None

    def _embedding_func(self):
        try:
            from lightrag.utils import wrap_embedding_func_with_attrs
        except Exception as exc:
            raise RuntimeError(
                "LightRAG requires the optional `lightrag-hku` package. Install it in the comparison "
                "environment with `pip install lightrag-hku`."
            ) from exc

        async def embed(texts: list[str]) -> np.ndarray:
            if self._encoder is None:
                self._encoder = DenseEncoder(
                    self.config.dense_model,
                    pooling=self.config.dense_pooling,
                    device=self.config.device,
                )
            return self._encoder.encode(texts, batch_size=self.config.dense_batch_size).astype(np.float32)

        return wrap_embedding_func_with_attrs(
            embedding_dim=dense_embedding_dim(self.config.dense_model),
            max_token_size=8192,
            model_name=f"umgprag-{self.config.dense_model}-{self.config.dense_pooling}",
        )(embed)

    async def _initialize(self):
        if self._rag is not None:
            return self._rag
        try:
            from lightrag import LightRAG
            from lightrag.llm.hf import hf_model_complete
        except Exception as exc:
            raise RuntimeError(
                "Could not import LightRAG core. Install `lightrag-hku` in a separate comparison environment."
            ) from exc

        self.config.workspace.mkdir(parents=True, exist_ok=True)
        self._rag = LightRAG(
            working_dir=str(self.config.workspace),
            llm_model_func=hf_model_complete,
            llm_model_name=self.config.llm_model,
            embedding_func=self._embedding_func(),
            embedding_batch_num=self.config.dense_batch_size,
            enable_llm_cache=True,
        )
        if hasattr(self._rag, "initialize_storages"):
            await self._rag.initialize_storages()
        return self._rag

    def _load_documents(self) -> tuple[str, list[dict]]:
        source_key, items = load_canonical_items(
            self.config.cache_dir,
            self.config.dataset,
            self.config.dense_model,
            "standard",
            self.config.dense_pooling,
        )
        if self.config.max_docs is not None:
            items = items[: self.config.max_docs]
        return source_key, items

    async def build_index(self, overwrite_marker: bool = False) -> dict:
        rag = await self._initialize()
        marker = lightrag_marker_path(self.config.workspace)
        if marker.is_file() and not overwrite_marker:
            return json.loads(marker.read_text(encoding="utf-8"))

        source_key, items = self._load_documents()
        texts = [item_text(item) for item in items]
        ids = [item_id(item, idx) for idx, item in enumerate(items)]
        if hasattr(rag, "ainsert"):
            await rag.ainsert(texts, ids=ids)
        else:
            rag.insert(texts, ids=ids)
        marker_data = {
            "complete": True,
            "dataset": self.config.dataset,
            "dense_model": self.config.dense_model,
            "dense_pooling": self.config.dense_pooling,
            "source_item_cache": source_key,
            "num_docs": len(items),
            "llm_model": self.config.llm_model,
            "working_dir": str(self.config.workspace),
        }
        marker.write_text(json.dumps(marker_data, indent=2, ensure_ascii=False), encoding="utf-8")
        return marker_data

    async def query_context(self, question: str) -> str:
        rag = await self._initialize()
        try:
            from lightrag import QueryParam
        except Exception as exc:
            raise RuntimeError("Could not import LightRAG QueryParam from `lightrag`.") from exc

        try:
            param = QueryParam(
                mode=self.config.mode,
                only_need_context=True,
                top_k=self.config.topk,
                chunk_top_k=self.config.topk,
                max_total_tokens=self.config.context_budget_tokens,
                enable_rerank=False,
            )
        except TypeError:
            param = QueryParam(mode=self.config.mode, only_need_context=True)

        if hasattr(rag, "aquery"):
            result = await rag.aquery(question, param=param)
        else:
            result = rag.query(question, param=param)
        if isinstance(result, dict):
            for key in ("context", "content", "response", "result"):
                if result.get(key):
                    return str(result[key])
            return json.dumps(result, ensure_ascii=False)
        return str(result or "")

    async def finalize(self) -> None:
        if self._rag is not None and hasattr(self._rag, "finalize_storages"):
            await self._rag.finalize_storages()


def run_async(coro):
    return asyncio.run(coro)
