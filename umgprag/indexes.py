from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from tqdm import tqdm

from .data import item_text_for_embedding, load_jsonl

try:
    from scipy import sparse as sp

    HAS_SCIPY = True
except ImportError:
    sp = None
    HAS_SCIPY = False


def safe_slug(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(value)).strip("_")


def mode_from_granularity(granularity: int | str) -> str:
    if str(granularity) in {"standard", "doc", "document"}:
        return "standard_rag"
    return f"chunk_{int(granularity)}"


def dense_cache_key(dataset: str, dense_model: str, granularity: int | str, dense_pooling: str = "auto") -> str:
    mode = mode_from_granularity(granularity)
    suffix = ""
    if dense_pooling != "auto":
        suffix = f"_pool-{dense_pooling}"
    return f"{dataset}_{dense_model}_{mode}{suffix}"


def sparse_cache_key(dataset: str, sparse_model: str, granularity: int | str) -> str:
    mode = mode_from_granularity(granularity)
    return f"{dataset}_splade-{safe_slug(sparse_model)}_{mode}"


class SimpleCSR:
    def __init__(self, data, indices, indptr, shape):
        self.data = np.asarray(data, dtype=np.float32)
        self.indices = np.asarray(indices, dtype=np.int32)
        self.indptr = np.asarray(indptr, dtype=np.int64)
        self.shape = tuple(int(x) for x in shape)
        self.nnz = int(self.data.size)

    def astype(self, dtype):
        return SimpleCSR(self.data.astype(dtype, copy=False), self.indices, self.indptr, self.shape)

    def dot(self, vector):
        vector = np.asarray(vector, dtype=np.float32)
        out = np.zeros(self.shape[0], dtype=np.float32)
        for row in range(self.shape[0]):
            start, end = int(self.indptr[row]), int(self.indptr[row + 1])
            if start != end:
                out[row] = float(np.dot(self.data[start:end], vector[self.indices[start:end]]))
        return out


def save_csr(path: Path, matrix) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if HAS_SCIPY:
        sp.save_npz(path, matrix)
    else:
        np.savez_compressed(
            path,
            data=matrix.data,
            indices=matrix.indices,
            indptr=matrix.indptr,
            shape=np.asarray(matrix.shape, dtype=np.int64),
        )


def load_csr(path: Path):
    if HAS_SCIPY:
        try:
            return sp.load_npz(path).astype(np.float32)
        except ValueError:
            loaded = np.load(path)
            fallback_keys = {"data", "indices", "indptr", "shape"}
            if fallback_keys.issubset(set(loaded.files)):
                return SimpleCSR(loaded["data"], loaded["indices"], loaded["indptr"], loaded["shape"]).astype(np.float32)
            raise
    loaded = np.load(path)
    return SimpleCSR(loaded["data"], loaded["indices"], loaded["indptr"], loaded["shape"]).astype(np.float32)


def dense_batches_to_csr(batches: list[np.ndarray]):
    if HAS_SCIPY:
        return sp.vstack([sp.csr_matrix(batch) for batch in batches], format="csr")
    data_parts, index_parts, indptr = [], [], [0]
    n_cols = int(batches[0].shape[1]) if batches else 0
    for batch in batches:
        batch = np.asarray(batch, dtype=np.float32)
        for row in batch:
            nz = np.flatnonzero(row)
            data_parts.append(row[nz].astype(np.float32, copy=False))
            index_parts.append(nz.astype(np.int32, copy=False))
            indptr.append(indptr[-1] + int(nz.size))
    data = np.concatenate(data_parts) if data_parts else np.asarray([], dtype=np.float32)
    indices = np.concatenate(index_parts) if index_parts else np.asarray([], dtype=np.int32)
    return SimpleCSR(data, indices, np.asarray(indptr, dtype=np.int64), (len(indptr) - 1, n_cols))


@dataclass
class ScoreIndex:
    key: str
    items: list[dict]
    embeddings: object
    is_sparse: bool = False

    @property
    def size(self) -> int:
        return len(self.items)

    def scores(self, query_vector: np.ndarray) -> np.ndarray:
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if self.is_sparse:
            return np.asarray(self.embeddings.dot(q), dtype=np.float32).reshape(-1)
        return np.dot(np.asarray(self.embeddings, dtype=np.float32), q).astype(np.float32, copy=False)

    def topk_from_scores(self, scores: np.ndarray, topk: int) -> list[dict]:
        k = min(int(topk), int(scores.shape[0]))
        if k <= 0:
            return []
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        out = []
        for rank, row_idx in enumerate(idx, start=1):
            item = dict(self.items[int(row_idx)])
            item.update({"rank": rank, "score": float(scores[int(row_idx)]), "index": int(row_idx)})
            if "doc_id" not in item:
                item["doc_id"] = str(item.get("chunk_id", "")).split(":::", 1)[0]
            return_title = item.get("title", "")
            if return_title is None:
                item["title"] = ""
            out.append(item)
        return out


def load_dense_index(cache_dir: str | Path, key: str) -> ScoreIndex:
    root = Path(cache_dir)
    emb_path = root / f"{key}_embeddings.npy"
    items_path = root / f"{key}_items.jsonl"
    if not emb_path.is_file() or not items_path.is_file():
        raise FileNotFoundError(f"Missing dense cache for {key}: {emb_path} / {items_path}")
    return ScoreIndex(key=key, items=load_jsonl(items_path), embeddings=np.load(emb_path).astype(np.float32), is_sparse=False)


def load_cache_items(cache_dir: str | Path, key: str) -> list[dict]:
    items_path = Path(cache_dir) / f"{key}_items.jsonl"
    if not items_path.is_file():
        raise FileNotFoundError(f"Missing item cache for {key}: {items_path}")
    return load_jsonl(items_path)


def canonical_item_cache_keys(
    dataset: str,
    dense_model: str,
    granularity: int | str,
    dense_pooling: str = "auto",
) -> list[str]:
    keys = []

    def add(model: str, pooling: str) -> None:
        key = dense_cache_key(dataset, model, granularity, pooling)
        if key not in keys:
            keys.append(key)

    add(dense_model, dense_pooling)
    add(dense_model, "auto")
    add("bge-m3", "auto")
    add("bert", "auto")
    return keys


def load_canonical_items(
    cache_dir: str | Path,
    dataset: str,
    dense_model: str,
    granularity: int | str,
    dense_pooling: str = "auto",
) -> tuple[str, list[dict]]:
    missing = []
    for key in canonical_item_cache_keys(dataset, dense_model, granularity, dense_pooling):
        try:
            return key, load_cache_items(cache_dir, key)
        except FileNotFoundError as exc:
            missing.append(str(exc))
    raise FileNotFoundError("No canonical item cache found:\n" + "\n".join(missing))


def build_dense_index_from_items(
    cache_dir: str | Path,
    key: str,
    items: Sequence[dict],
    dense_model: str,
    dense_pooling: str = "auto",
    device: str = "auto",
    batch_size: int = 16,
) -> ScoreIndex:
    root = Path(cache_dir)
    emb_path = root / f"{key}_embeddings.npy"
    items_path = root / f"{key}_items.jsonl"
    if emb_path.is_file() and items_path.is_file():
        return load_dense_index(root, key)
    encoder = DenseEncoder(dense_model, pooling=dense_pooling, device=device)
    texts = [item_text_for_embedding(item) for item in items]
    embeddings = encoder.encode(texts, batch_size=batch_size)
    root.mkdir(parents=True, exist_ok=True)
    np.save(emb_path, embeddings.astype(np.float32))
    write_items(items_path, items)
    return ScoreIndex(key=key, items=list(items), embeddings=embeddings.astype(np.float32), is_sparse=False)


def load_sparse_index(cache_dir: str | Path, key: str) -> ScoreIndex:
    root = Path(cache_dir)
    emb_path = root / f"{key}_embeddings_csr.npz"
    items_path = root / f"{key}_items.jsonl"
    if not emb_path.is_file() or not items_path.is_file():
        raise FileNotFoundError(f"Missing sparse cache for {key}: {emb_path} / {items_path}")
    return ScoreIndex(key=key, items=load_jsonl(items_path), embeddings=load_csr(emb_path), is_sparse=True)


def write_items(path: Path, items: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


class DenseEncoder:
    def __init__(self, model_type: str, pooling: str = "auto", device: str = "auto"):
        self.model_type = model_type
        self.pooling = pooling
        self.device_arg = device
        self.model_name = {
            "bert": "bert-base-uncased",
            "bge-m3": "BAAI/bge-m3",
            "qwen": "Qwen/Qwen3-Embedding-4B",
            "deberta-v3-base": "microsoft/deberta-v3-base",
            "deberta-v3": "microsoft/deberta-v3-base",
        }.get(model_type, model_type)
        self._st_model = None
        self._tokenizer = None
        self._model = None

    def _device(self):
        import torch

        return "cuda" if self.device_arg in {"auto", "cuda"} and torch.cuda.is_available() else "cpu"

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        use_sentence_transformer = (
            ("bge-m3" in self.model_name.lower() and self.pooling == "auto")
            or ("qwen" in self.model_name.lower() and self.pooling == "auto")
        )
        if use_sentence_transformer:
            try:
                from sentence_transformers import SentenceTransformer

                if self._st_model is None:
                    self._st_model = SentenceTransformer(
                        self.model_name,
                        tokenizer_kwargs={"padding_side": "left"},
                        trust_remote_code=True,
                    )
                    self._st_model.to(self._device())
                kwargs = {
                    "batch_size": batch_size,
                    "convert_to_numpy": True,
                    "normalize_embeddings": True,
                    "show_progress_bar": False,
                }
                if "qwen" in self.model_name.lower():
                    kwargs["prompt_name"] = "query"
                return self._st_model.encode(list(texts), **kwargs).astype(np.float32)
            except ImportError:
                pass
        return self._encode_transformers(texts, batch_size=batch_size)

    def _encode_transformers(self, texts: Sequence[str], batch_size: int) -> np.ndarray:
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoTokenizer

        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
            if self._tokenizer.pad_token_id is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
        if self._model is None:
            self._model = AutoModel.from_pretrained(self.model_name, trust_remote_code=True).to(self._device()).eval()

        all_emb = []
        with torch.no_grad():
            for start in tqdm(range(0, len(texts), batch_size), desc=f"dense encode {self.model_type}", leave=False):
                batch = list(texts[start : start + batch_size])
                inputs = self._tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(self._device())
                out = self._model(**inputs)
                if self.pooling == "eos":
                    attention = inputs["attention_mask"]
                    last_nonpad = attention.sum(dim=1) - 1
                    eos_id = self._tokenizer.eos_token_id
                    if eos_id is not None:
                        eos_mask = (inputs["input_ids"] == eos_id) & attention.bool()
                        positions = torch.arange(inputs["input_ids"].shape[1], device=inputs["input_ids"].device)
                        positions = positions.unsqueeze(0).expand_as(inputs["input_ids"])
                        eos_positions = torch.where(eos_mask, positions, torch.full_like(positions, -1))
                        last_eos = eos_positions.max(dim=1).values
                        token_pos = torch.where(last_eos >= 0, last_eos, last_nonpad)
                    else:
                        token_pos = last_nonpad
                    emb = out.last_hidden_state[
                        torch.arange(inputs["input_ids"].shape[0], device=inputs["input_ids"].device),
                        token_pos,
                    ]
                elif self.pooling == "cls" or ("bge-m3" in self.model_name.lower() and self.pooling == "cls"):
                    emb = out.last_hidden_state[:, 0, :]
                elif "qwen" in self.model_name.lower():
                    lengths = inputs["attention_mask"].sum(dim=1) - 1
                    emb = out.last_hidden_state[torch.arange(inputs["input_ids"].shape[0], device=inputs["input_ids"].device), lengths]
                else:
                    mask = inputs["attention_mask"].unsqueeze(-1).float()
                    emb = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                all_emb.append(F.normalize(emb, p=2, dim=1).float().cpu().numpy())
        return np.vstack(all_emb).astype(np.float32)


class SpladeEncoder:
    def __init__(self, model_name: str = "naver/splade-cocondenser-ensembledistil", device: str = "auto"):
        self.model_name = model_name
        self.device_arg = device
        self._tokenizer = None
        self._model = None

    def _device(self):
        import torch

        return "cuda" if self.device_arg in {"auto", "cuda"} and torch.cuda.is_available() else "cpu"

    def _ensure_model(self):
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self._model is None:
            self._model = AutoModelForMaskedLM.from_pretrained(self.model_name).to(self._device()).eval()

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 8,
        max_length: int = 256,
        show_progress: bool = True,
        desc: str = "SPLADE encode",
    ) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        self._ensure_model()
        out_batches = []
        iterator = range(0, len(texts), batch_size)
        if show_progress and len(texts) > batch_size:
            iterator = tqdm(iterator, desc=desc, leave=True, unit="batch")
        with torch.no_grad():
            for start in iterator:
                batch = list(texts[start : start + batch_size])
                inputs = self._tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(self._device())
                logits = self._model(**inputs).logits
                acts = torch.log1p(F.relu(logits)) * inputs["attention_mask"].unsqueeze(-1)
                z = torch.max(acts, dim=1).values
                out_batches.append(z.float().cpu().numpy().astype(np.float32))
        return np.vstack(out_batches)


def build_splade_index_from_items(
    cache_dir: str | Path,
    key: str,
    items: Sequence[dict],
    sparse_model: str,
    device: str = "auto",
    batch_size: int = 4,
    max_length: int = 256,
) -> ScoreIndex:
    root = Path(cache_dir)
    emb_path = root / f"{key}_embeddings_csr.npz"
    items_path = root / f"{key}_items.jsonl"
    if emb_path.is_file() and items_path.is_file():
        return load_sparse_index(root, key)
    encoder = SpladeEncoder(sparse_model, device=device)
    texts = [item_text_for_embedding(item) for item in items]
    dense_batches = []
    iterator = tqdm(
        range(0, len(texts), batch_size),
        desc=f"build {key}",
        leave=True,
        unit="batch",
    )
    for start in iterator:
        dense_batches.append(
            encoder.encode(
                texts[start : start + batch_size],
                batch_size=batch_size,
                max_length=max_length,
                show_progress=False,
            )
        )
    matrix = dense_batches_to_csr(dense_batches)
    save_csr(emb_path, matrix)
    write_items(items_path, items)
    return ScoreIndex(key=key, items=list(items), embeddings=matrix, is_sparse=True)
