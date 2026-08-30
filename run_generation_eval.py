#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import traceback
import warnings
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from tqdm import tqdm

from umgprag.comparison_methods import ComparisonContextBuilder, MsPoeGenerator, PineGenerator, ReplugGenerator, retrieval_source_method
from umgprag.data import format_context, load_validation_data, records_with_gold_answer
from umgprag.metrics import generation_metrics
from umgprag.strategies import StrategyFactory, build_strategy


GENERATION_METHODS = [
    "no_rag",
    "standard_rag",
    "summarized_rag",
    "splade_only",
    "simple_hybrid",
    "reranker",
    "longrag",
    "longllmlingua",
    "ms_poe",
    "ms_poe_fixed",
    "pine",
    "replug",
    "lightrag",
    "umg",
    "umgp",
]

DEFAULT_GENERATION_METHODS = ["standard_rag", "splade_only", "simple_hybrid", "umg", "umgp"]
DEFAULT_MS_POE_IMPL = "bair_position_hook"
MS_POE_IMPL_VERSIONS = {
    "bair_position_hook": "bair_position_hook_v3_len8192",
    "headwise_rope": "headwise_rope_v2",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RAG generation with interchangeable retrieval strategies.")
    parser.add_argument("--dataset", choices=["nq", "hotpotqa"], default="nq")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=DEFAULT_GENERATION_METHODS,
        choices=GENERATION_METHODS,
    )
    parser.add_argument("--generator", choices=["qwen", "llama"], default="qwen")
    parser.add_argument("--dense_model", default="bge-m3")
    parser.add_argument("--dense_pooling", default="auto", choices=["auto", "mean", "cls", "eos"])
    parser.add_argument("--sparse_model", default="naver/splade-cocondenser-ensembledistil")
    parser.add_argument("--reranker_model", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--granularity", type=int, default=4)
    parser.add_argument(
        "--umg_granularities",
        nargs="+",
        type=int,
        default=[2, 4, 8, 16, 32],
        help="Granularities used by umg/umgp when retrieval is built inside this script.",
    )
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--max_questions", type=int, default=None)
    parser.add_argument("--context_budget_tokens", type=int, default=900)
    parser.add_argument("--cache_dir", default="database_cache")
    parser.add_argument("--data_root", default="kilt_data_processing")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--build_dense", action="store_true")
    parser.add_argument("--build_sparse", action="store_true")
    parser.add_argument("--dense_batch_size", type=int, default=16)
    parser.add_argument("--splade_batch_size", type=int, default=4)
    parser.add_argument("--retrieval_dir", default=None, help="Use saved retrieval JSON files from this directory.")
    parser.add_argument("--context_cache_dir", default=None, help="Cache post-retrieval contexts for compression methods.")
    parser.add_argument("--skip_existing", action="store_true", help="Skip complete existing generation files.")
    parser.add_argument("--continue_on_error", action="store_true", help="Write an error JSON and continue when a method fails.")
    parser.add_argument("--llmlingua_model", default="")
    parser.add_argument("--llmlingua_device", default="")
    parser.add_argument("--llmlingua_torch_dtype", default="bfloat16", choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"])
    parser.add_argument("--llmlingua_rate", type=float, default=0.55)
    parser.add_argument("--llmlingua_dynamic_ratio", type=float, default=0.3)
    parser.add_argument("--llmlingua_context_budget", default="+100")
    parser.add_argument("--pine_repo", default="external/PINE")
    parser.add_argument("--replug_temperature", type=float, default=0.1)
    parser.add_argument("--replug_max_new_tokens", type=int, default=50)
    parser.add_argument("--replug_max_input_tokens", type=int, default=0)
    parser.add_argument("--ms_poe_repo", default="external/Ms-PoE")
    parser.add_argument("--ms_poe_impl", default=DEFAULT_MS_POE_IMPL, choices=sorted(MS_POE_IMPL_VERSIONS))
    parser.add_argument("--ms_poe_apply_layers", default="")
    parser.add_argument("--ms_poe_head_type", default="normal")
    parser.add_argument("--ms_poe_compress_ratio_min", type=float, default=1.2)
    parser.add_argument("--ms_poe_compress_ratio_max", type=float, default=1.8)
    parser.add_argument(
        "--ms_poe_min_prompt_tokens",
        type=int,
        default=8192,
        help="Apply BAIR-style MS-PoE only when the prompt is at least this long. Short RAG prompts use identity positions.",
    )
    parser.add_argument("--output_dir", default="results/generation")
    return parser.parse_args()


def write_json_atomic(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


def is_complete_generation_result(path: Path, args: argparse.Namespace, method: str, records: list[dict]) -> bool:
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if data.get("complete") is not True:
        return False
    expected = {
        "dataset": args.dataset,
        "generator": args.generator,
        "method": method,
        "dense_model": args.dense_model,
        "dense_pooling": args.dense_pooling,
        "sparse_model": args.sparse_model,
        "topk": args.topk,
        "num_questions": len(records),
    }
    for key, value in expected.items():
        if data.get(key) != value:
            return False
    predictions = data.get("predictions")
    traces = data.get("traces")
    metrics = data.get("generation_metrics")
    if not isinstance(predictions, dict) or not isinstance(traces, list) or not isinstance(metrics, dict):
        return False
    expected_ids = {str(rec.get("id", "")) for rec in records}
    if set(predictions) != expected_ids:
        return False
    trace_ids = {str(trace.get("id", "")) for trace in traces}
    if trace_ids != expected_ids:
        return False
    if method in {"ms_poe", "ms_poe_fixed"}:
        method_config = data.get("method_config") or {}
        if method_config.get("ms_poe_impl_version") != MS_POE_IMPL_VERSIONS[args.ms_poe_impl]:
            return False
    return True


def load_saved_retrieval(path: Path, args: argparse.Namespace, method: str, records: list[dict]) -> dict[str, list[dict]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing retrieval JSON for {method}: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("complete") is not True or data.get("retrieval_text_full") is not True:
        raise ValueError(f"Retrieval JSON is not a complete full-text file: {path}")
    expected = {
        "dataset": args.dataset,
        "method": method,
        "dense_model": args.dense_model,
        "dense_pooling": args.dense_pooling,
        "sparse_model": args.sparse_model,
        "topk": args.topk,
    }
    for key, value in expected.items():
        if data.get(key) != value:
            raise ValueError(f"Retrieval JSON {path} has {key}={data.get(key)!r}, expected {value!r}")
    by_id = {}
    for example in data.get("examples", []):
        qid = str(example.get("id", ""))
        retrieved = example.get("retrieved", [])
        if not isinstance(retrieved, list):
            raise ValueError(f"Retrieval JSON {path} has invalid retrieved list for id={qid}")
        by_id[qid] = retrieved
    missing = [str(rec.get("id", "")) for rec in records if str(rec.get("id", "")) not in by_id]
    if missing:
        raise ValueError(f"Retrieval JSON {path} is missing {len(missing)} requested ids; first={missing[0]}")
    return by_id


def write_error_result(
    path: Path,
    args: argparse.Namespace,
    method: str,
    error: Exception,
    retrieval_json: str | None,
    traceback_text: str | None = None,
) -> None:
    result = {
        "dataset": args.dataset,
        "generator": args.generator,
        "method": method,
        "dense_model": args.dense_model,
        "dense_pooling": args.dense_pooling,
        "sparse_model": args.sparse_model,
        "granularity": args.granularity,
        "topk": args.topk,
        "num_questions": 0,
        "generation_metrics": {},
        "complete": False,
        "retrieval_reused": bool(args.retrieval_dir),
        "retrieval_dir": args.retrieval_dir,
        "retrieval_json": retrieval_json,
        "error": f"{type(error).__name__}: {error}",
        "traceback": traceback_text,
        "predictions": {},
        "traces": [],
    }
    write_json_atomic(path, result)


def context_cache_config(args: argparse.Namespace, method: str, source_method: str) -> dict:
    cfg = {
        "dataset": args.dataset,
        "method": method,
        "source_retrieval_method": source_method,
        "dense_model": args.dense_model,
        "dense_pooling": args.dense_pooling,
        "sparse_model": args.sparse_model,
        "topk": args.topk,
        "context_budget_tokens": args.context_budget_tokens,
        "llmlingua_model": args.llmlingua_model,
        "llmlingua_device": args.llmlingua_device,
        "llmlingua_torch_dtype": args.llmlingua_torch_dtype,
        "llmlingua_rate": args.llmlingua_rate,
        "llmlingua_dynamic_ratio": args.llmlingua_dynamic_ratio,
        "llmlingua_context_budget": args.llmlingua_context_budget,
    }
    if method in {"ms_poe", "ms_poe_fixed"}:
        cfg.update(
            {
                "ms_poe_apply_layers": args.ms_poe_apply_layers,
                "ms_poe_head_type": args.ms_poe_head_type,
                "ms_poe_compress_ratio_min": args.ms_poe_compress_ratio_min,
                "ms_poe_compress_ratio_max": args.ms_poe_compress_ratio_max,
                "ms_poe_min_prompt_tokens": args.ms_poe_min_prompt_tokens,
                "ms_poe_impl": args.ms_poe_impl,
                "ms_poe_impl_version": MS_POE_IMPL_VERSIONS[args.ms_poe_impl],
            }
        )
    if method == "replug":
        cfg.update(
            {
                "replug_temperature": args.replug_temperature,
                "replug_max_new_tokens": args.replug_max_new_tokens,
                "replug_max_input_tokens": args.replug_max_input_tokens,
            }
        )
    return cfg


def retrieval_signature(retrieved: list[dict]) -> str:
    compact = [
        {
            "rank": row.get("rank"),
            "doc_id": row.get("doc_id"),
            "chunk_id": row.get("chunk_id"),
            "granularity": row.get("granularity"),
            "text": row.get("text", ""),
        }
        for row in retrieved
    ]
    raw = json.dumps(compact, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def context_cache_path(args: argparse.Namespace, method: str, source_method: str, qid: str, retrieved: list[dict]) -> Path | None:
    if not args.context_cache_dir:
        return None
    cfg = context_cache_config(args, method, source_method)
    cfg["retrieval_signature"] = retrieval_signature(retrieved)
    cfg_hash = hashlib.sha1(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return (
        Path(args.context_cache_dir)
        / args.dataset
        / args.dense_model
        / source_method
        / method
        / cfg_hash
        / f"{qid}.json"
    )


def load_or_build_context(
    args: argparse.Namespace,
    context_builder: ComparisonContextBuilder,
    method: str,
    source_method: str,
    qid: str,
    question: str,
    retrieved: list[dict],
) -> tuple[str | None, bool]:
    cache_path = context_cache_path(args, method, source_method, qid, retrieved)
    if cache_path and cache_path.is_file():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if data.get("complete") is True and data.get("method") == method:
                return data.get("context"), True
        except Exception:
            pass
    context = context_builder.build(method, question, retrieved)
    if cache_path:
        data = {
            "complete": True,
            "dataset": args.dataset,
            "method": method,
            "source_retrieval_method": source_method,
            "dense_model": args.dense_model,
            "dense_pooling": args.dense_pooling,
            "sparse_model": args.sparse_model,
            "qid": qid,
            "question": question,
            "context": context,
        }
        write_json_atomic(cache_path, data)
    return context, False


def load_generator(name: str, device: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if name == "qwen":
        model_id = "Qwen/Qwen2.5-3B-Instruct"
        dtype = "auto"
    elif name == "llama":
        model_id = "meta-llama/Llama-3.2-3B-Instruct"
        dtype = torch.float16 if torch.cuda.is_available() and device != "cpu" else torch.float32
    else:
        raise ValueError(f"Unknown generator: {name}")
    print(f"[generator] Loading {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=dtype,
        device_map={"": 0} if device != "cpu" else None,
    )
    if device == "cpu":
        model.to("cpu")
    if tokenizer.pad_token_id is not None:
        model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.eval()
    return model, tokenizer


def generate_answer(model, tokenizer, question: str, context: str | None, generator: str) -> str:
    import torch

    if context:
        user = (
            "You are a factoid QA assistant. Use the context to answer.\n"
            "Return ONLY the answer as a short phrase; no sentences, no punctuation.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
        )
    else:
        user = (
            "You are a factoid QA assistant. Answer based on your knowledge.\n"
            "Return ONLY the answer as a short phrase; no sentences, no punctuation.\n\n"
            f"Question: {question}\n\nAnswer:"
        )
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": user},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    generate_kwargs = {"max_new_tokens": 50}
    if tokenizer.pad_token_id is not None:
        generate_kwargs["pad_token_id"] = tokenizer.pad_token_id
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        output = model.generate(**inputs, **generate_kwargs)
    gen_only = [out[len(inp) :] for inp, out in zip(inputs.input_ids, output)]
    response = tokenizer.batch_decode(gen_only, skip_special_tokens=True)[0]
    return response.strip().split("\n")[0].strip() or "unknown"


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = records_with_gold_answer(load_validation_data(args.dataset, args.data_root))
    if args.max_questions is not None:
        records = records[: args.max_questions]

    methods_to_run = []
    for method in args.methods:
        path = out_dir / f"{args.dataset}_{args.generator}_{method}.json"
        if args.skip_existing and is_complete_generation_result(path, args, method, records):
            print(f"[skip] {args.dataset}/{args.generator}/{method}: complete result exists at {path}")
            continue
        methods_to_run.append(method)

    if not methods_to_run:
        print(f"[done] All requested generation results already complete in {out_dir}")
        return

    saved_retrieval_by_method = {}
    saved_retrieval_path_by_method = {}
    if args.retrieval_dir:
        retrieval_dir = Path(args.retrieval_dir)
        for method in methods_to_run:
            if method == "no_rag":
                continue
            source_method = retrieval_source_method(method)
            if source_method in saved_retrieval_by_method:
                saved_retrieval_by_method[method] = saved_retrieval_by_method[source_method]
                saved_retrieval_path_by_method[method] = saved_retrieval_path_by_method[source_method]
                continue
            retrieval_path = retrieval_dir / f"{args.dataset}_{source_method}_retrieval.json"
            saved = load_saved_retrieval(retrieval_path, args, source_method, records)
            saved_retrieval_by_method[source_method] = saved
            saved_retrieval_path_by_method[source_method] = str(retrieval_path)
            saved_retrieval_by_method[method] = saved
            saved_retrieval_path_by_method[method] = str(retrieval_path)

    default_generator_methods = [method for method in methods_to_run if method not in {"ms_poe", "ms_poe_fixed", "pine", "replug"}]
    model, tokenizer = (None, None)
    if default_generator_methods:
        model, tokenizer = load_generator(args.generator, args.device)
    context_builder = ComparisonContextBuilder(
        dataset=args.dataset,
        cache_dir=args.cache_dir,
        llmlingua_model=args.llmlingua_model,
        llmlingua_device=args.llmlingua_device,
        llmlingua_torch_dtype=args.llmlingua_torch_dtype,
        llmlingua_rate=args.llmlingua_rate,
        llmlingua_dynamic_ratio=args.llmlingua_dynamic_ratio,
        llmlingua_context_budget=args.llmlingua_context_budget,
    )
    ms_poe_generator = None
    pine_generator = None
    replug_generator = None
    factory = None
    if not args.retrieval_dir:
        factory = StrategyFactory(
            dataset=args.dataset,
            dense_model=args.dense_model,
            sparse_model=args.sparse_model,
            cache_dir=args.cache_dir,
            device=args.device,
            dense_pooling=args.dense_pooling,
            build_dense=args.build_dense,
            build_sparse=args.build_sparse,
            dense_batch_size=args.dense_batch_size,
            splade_batch_size=args.splade_batch_size,
        )

    for method in methods_to_run:
        path = out_dir / f"{args.dataset}_{args.generator}_{method}.json"
        strategy = None
        source_method = retrieval_source_method(method)
        if method != "no_rag" and not args.retrieval_dir:
            assert factory is not None
            strategy = build_strategy(
                source_method,
                factory,
                granularity=args.granularity,
                umg_granularities=args.umg_granularities,
                reranker_model=args.reranker_model,
                context_budget_tokens=args.context_budget_tokens,
            )
        predictions = {}
        traces = []
        try:
            if method in {"ms_poe", "ms_poe_fixed"} and ms_poe_generator is None:
                ms_poe_generator = MsPoeGenerator(
                    args.generator,
                    args.device,
                    repo_path=args.ms_poe_repo,
                    impl=args.ms_poe_impl,
                    apply_layers=args.ms_poe_apply_layers,
                    head_type=args.ms_poe_head_type,
                    compress_ratio_min=args.ms_poe_compress_ratio_min,
                    compress_ratio_max=args.ms_poe_compress_ratio_max,
                    min_prompt_tokens=args.ms_poe_min_prompt_tokens,
                    cache_dir=args.cache_dir,
                )
            if method == "pine" and pine_generator is None:
                pine_generator = PineGenerator(args.generator, args.device, repo_path=args.pine_repo)
            if method == "replug" and replug_generator is None:
                replug_generator = ReplugGenerator(
                    args.generator,
                    args.device,
                    temperature=args.replug_temperature,
                    max_new_tokens=args.replug_max_new_tokens,
                    max_input_tokens=args.replug_max_input_tokens,
                )
            cache_hits = 0
            cache_writes = 0
            for rec in tqdm(records, desc=f"{args.dataset}/{args.generator}/{method}", unit="q"):
                question = rec["input"].strip()
                qid = str(rec.get("id", ""))
                cache_hit = False
                if method == "no_rag":
                    retrieved = []
                elif args.retrieval_dir:
                    retrieved = saved_retrieval_by_method[method][str(rec.get("id", ""))]
                else:
                    retrieved = strategy.retrieve(question, topk=args.topk) if strategy is not None else []
                if method == "pine":
                    assert pine_generator is not None
                    pred = pine_generator.generate(question, retrieved)
                    context = None
                elif method == "replug":
                    assert replug_generator is not None
                    pred = replug_generator.generate(question, retrieved)
                    context = None
                elif method in {"ms_poe", "ms_poe_fixed"}:
                    assert ms_poe_generator is not None
                    context, cache_hit = load_or_build_context(
                        args,
                        context_builder,
                        method,
                        source_method,
                        qid,
                        question,
                        retrieved,
                    )
                    cache_hits += int(cache_hit)
                    cache_writes += int(not cache_hit and args.context_cache_dir is not None)
                    pred = ms_poe_generator.generate(question, context)
                else:
                    assert model is not None and tokenizer is not None
                    context, cache_hit = load_or_build_context(
                        args,
                        context_builder,
                        method,
                        source_method,
                        qid,
                        question,
                        retrieved,
                    )
                    cache_hits += int(cache_hit)
                    cache_writes += int(not cache_hit and args.context_cache_dir is not None)
                    pred = generate_answer(model, tokenizer, question, context, args.generator)
                predictions[qid] = pred
                traces.append(
                    {
                        "id": qid,
                        "question": question,
                        "prediction": pred,
                        "source_retrieval_method": source_method,
                        "retrieved": [
                            {
                                "rank": row.get("rank"),
                                "score": row.get("score"),
                                "doc_id": row.get("doc_id"),
                                "chunk_id": row.get("chunk_id"),
                                "granularity": row.get("granularity"),
                                "source_chunk_id": row.get("source_chunk_id"),
                                "source_granularity": row.get("source_granularity"),
                                "promoted_from_granularity": row.get("promoted_from_granularity"),
                                "promoted_to_granularity": row.get("promoted_to_granularity"),
                                "evidence_count": row.get("evidence_count"),
                                "text": row.get("text", "")[:500],
                            }
                            for row in retrieved
                        ],
                        "context_cache_hit": bool(method not in {"pine", "replug"} and cache_hit),
                        "mspoe_applied": getattr(ms_poe_generator, "last_mspoe_applied", None)
                        if method in {"ms_poe", "ms_poe_fixed"}
                        else None,
                        "mspoe_prompt_tokens": getattr(ms_poe_generator, "last_prompt_tokens", None)
                        if method in {"ms_poe", "ms_poe_fixed"}
                        else None,
                    }
                )
        except Exception as exc:
            if not args.continue_on_error:
                raise
            tb = traceback.format_exc()
            print(f"[error] {args.dataset}/{args.generator}/{method}: {type(exc).__name__}: {exc}\n{tb}")
            write_error_result(path, args, method, exc, saved_retrieval_path_by_method.get(method), tb)
            continue
        metrics = generation_metrics(records, predictions)
        result = {
            "dataset": args.dataset,
            "generator": args.generator,
            "method": method,
            "dense_model": args.dense_model,
            "dense_pooling": args.dense_pooling,
            "sparse_model": args.sparse_model,
            "granularity": args.granularity,
            "topk": args.topk,
            "num_questions": len(records),
            "generation_metrics": metrics,
            "complete": True,
            "retrieval_reused": bool(args.retrieval_dir),
            "retrieval_dir": args.retrieval_dir,
            "retrieval_json": saved_retrieval_path_by_method.get(method),
            "source_retrieval_method": source_method,
            "context_cache_dir": args.context_cache_dir,
            "context_cache_hits": cache_hits,
            "context_cache_writes": cache_writes,
            "method_config": context_cache_config(args, method, source_method),
            "predictions": predictions,
            "traces": traces,
        }
        write_json_atomic(path, result)
        print(f"[done] {method}: EM={metrics['exact_match']:.4f} F1={metrics['f1']:.4f}")


if __name__ == "__main__":
    main()
