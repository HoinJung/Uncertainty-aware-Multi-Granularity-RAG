#!/usr/bin/env python3
from __future__ import annotations

import argparse

from umgprag.indexes import (
    build_dense_index_from_items,
    build_splade_index_from_items,
    dense_cache_key,
    load_canonical_items,
    sparse_cache_key,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build SPLADE sparse caches aligned to existing dense item caches.")
    parser.add_argument("--datasets", nargs="+", default=["nq", "hotpotqa"], choices=["nq", "hotpotqa"])
    parser.add_argument("--dense_model", default="bge-m3")
    parser.add_argument("--dense_pooling", default="auto", choices=["auto", "mean", "cls", "eos"])
    parser.add_argument("--sparse_model", default="naver/splade-cocondenser-ensembledistil")
    parser.add_argument("--granularities", nargs="+", default=["4"], help="Use standard or integers, e.g. standard 2 4 8 16 32.")
    parser.add_argument("--cache_dir", default="database_cache")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--build_dense", action="store_true", help="Build missing dense caches for the requested pooling.")
    parser.add_argument("--dense_batch_size", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=256)
    return parser.parse_args()


def normalize_granularity(value: str):
    return value if value in {"standard", "doc", "document"} else int(value)


def main() -> None:
    args = parse_args()
    for dataset in args.datasets:
        for raw_g in args.granularities:
            granularity = normalize_granularity(raw_g)
            d_key = dense_cache_key(dataset, args.dense_model, granularity, args.dense_pooling)
            s_key = sparse_cache_key(dataset, args.sparse_model, granularity)
            source_key, items = load_canonical_items(
                args.cache_dir,
                dataset,
                args.dense_model,
                granularity,
                args.dense_pooling,
            )
            if args.build_dense:
                dense = build_dense_index_from_items(
                    args.cache_dir,
                    d_key,
                    items,
                    dense_model=args.dense_model,
                    dense_pooling=args.dense_pooling,
                    device=args.device,
                    batch_size=args.dense_batch_size,
                )
                items = dense.items
                source_key = d_key
            print(f"[build] {dataset} granularity={granularity} items={len(items)} item_source={source_key} sparse_key={s_key}")
            build_splade_index_from_items(
                args.cache_dir,
                s_key,
                items,
                sparse_model=args.sparse_model,
                device=args.device,
                batch_size=args.batch_size,
                max_length=args.max_length,
            )
            print(f"[done] {s_key}")


if __name__ == "__main__":
    main()
