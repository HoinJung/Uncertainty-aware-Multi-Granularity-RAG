#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from umgprag.comparison_methods import retrieval_source_method


DEFAULT_METHODS = [
    "standard_rag",
    "summarized_rag",
    "longllmlingua",
    "longrag",
    "ms_poe_fixed",
    "pine",
    "replug",
    "simple_hybrid",
    "umg",
    "umgp",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure wall-clock time and GPU memory for retrieval+generation RAG methods. "
            "Defaults to the paper-facing NQ / Qwen3-Embed retriever / Llama generator setting."
        )
    )
    parser.add_argument("--dataset", default="nq", choices=["nq", "hotpotqa"])
    parser.add_argument("--dense_model", default="qwen")
    parser.add_argument("--dense_pooling", default="eos", choices=["auto", "mean", "cls", "eos"])
    parser.add_argument("--generator", default="llama", choices=["qwen", "llama"])
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    parser.add_argument("--sample_size", type=int, default=100)
    parser.add_argument("--main_gpu", default="0", help="Physical GPU id for retrieval/generation.")
    parser.add_argument("--aux_gpu", default="1", help="Physical GPU id for auxiliary compressor/summarizer.")
    parser.add_argument("--poll_seconds", type=float, default=0.5)
    parser.add_argument("--aux_warmup_seconds", type=float, default=4.0)
    parser.add_argument("--sparse_model", default="naver/splade-cocondenser-ensembledistil")
    parser.add_argument("--reranker_model", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--granularity", type=int, default=4)
    parser.add_argument(
        "--umg_granularities",
        nargs="+",
        type=int,
        default=[2, 4, 8, 16, 32],
        help="Granularities used by umg/umgp retrieval.",
    )
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--context_budget_tokens", type=int, default=900)
    parser.add_argument("--cache_dir", default="database_cache")
    parser.add_argument("--data_root", default="kilt_data_processing")
    parser.add_argument("--dense_batch_size", type=int, default=16)
    parser.add_argument("--splade_batch_size", type=int, default=4)
    parser.add_argument("--build_dense", action="store_true")
    parser.add_argument("--build_sparse", action="store_true")
    parser.add_argument("--python_bin", default=sys.executable)
    parser.add_argument("--output_dir", default="results/efficiency/nq_qwen_llama")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--continue_on_error", action="store_true", default=True)
    parser.add_argument("--pytorch_cuda_alloc_conf", default="expandable_segments:True")
    parser.add_argument("--llmlingua_model", default="")
    parser.add_argument("--llmlingua_torch_dtype", default="bfloat16")
    parser.add_argument("--llmlingua_rate", type=float, default=0.55)
    parser.add_argument("--llmlingua_dynamic_ratio", type=float, default=0.3)
    parser.add_argument("--llmlingua_context_budget", default="+100")
    parser.add_argument(
        "--summarized_aux_model",
        default="",
        help=(
            "Optional model to hold on aux_gpu while benchmarking summarized_rag. "
            "This measures the memory footprint of an on-the-fly summarizer assumption; "
            "the current summarized_rag implementation still uses cached/extractive summaries."
        ),
    )
    parser.add_argument("--pine_repo", default="external/PINE")
    parser.add_argument("--ms_poe_repo", default="external/Ms-PoE")
    parser.add_argument("--ms_poe_impl", default="bair_position_hook")
    parser.add_argument("--ms_poe_apply_layers", default="")
    parser.add_argument("--ms_poe_head_type", default="normal")
    parser.add_argument("--ms_poe_compress_ratio_min", type=float, default=1.2)
    parser.add_argument("--ms_poe_compress_ratio_max", type=float, default=1.8)
    parser.add_argument("--ms_poe_min_prompt_tokens", type=int, default=8192)
    parser.add_argument("--replug_temperature", type=float, default=0.1)
    parser.add_argument("--replug_max_new_tokens", type=int, default=50)
    parser.add_argument("--replug_max_input_tokens", type=int, default=0)
    return parser.parse_args()


def print_cmd(cmd: list[str], env: dict[str, str] | None = None) -> None:
    env_bits = []
    if env:
        for key in ["CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF"]:
            if key in env:
                env_bits.append(f"{key}={env[key]}")
    rendered = " ".join(env_bits + [shell_quote(part) for part in cmd])
    print(f"+ {rendered}", flush=True)


def shell_quote(value: str) -> str:
    if not value:
        return "''"
    safe = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_+-=.,/:@"
    if all(ch in safe for ch in value):
        return value
    return "'" + value.replace("'", "'\"'\"'") + "'"


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "method",
        "retrieval_source_method",
        "dataset",
        "dense_model",
        "dense_pooling",
        "generator",
        "num_questions",
        "status",
        "retrieval_wall_seconds",
        "generation_wall_seconds",
        "total_wall_seconds",
        "seconds_per_question",
        "retrieval_peak_total_mib",
        "generation_peak_total_mib",
        "peak_total_mib",
        "peak_delta_total_mib",
        "peak_main_gpu_mib",
        "peak_aux_gpu_mib",
        "peak_delta_main_gpu_mib",
        "peak_delta_aux_gpu_mib",
        "answer_recall_at_k",
        "exact_match",
        "f1",
        "retrieval_returncode",
        "generation_returncode",
        "notes",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def gpu_memory_mib(gpu_ids: list[str]) -> dict[str, int]:
    if not gpu_ids:
        return {}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                "-i",
                ",".join(gpu_ids),
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return {gpu_id: 0 for gpu_id in gpu_ids}
    values = []
    for line in out.splitlines():
        stripped = line.strip().split()[0] if line.strip() else "0"
        try:
            values.append(int(float(stripped)))
        except ValueError:
            values.append(0)
    return {gpu_id: values[idx] if idx < len(values) else 0 for idx, gpu_id in enumerate(gpu_ids)}


def aux_model_holder_cmd(args: argparse.Namespace, model_name: str) -> list[str]:
    code = r"""
import os
import time
import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

model_name = os.environ["AUX_MODEL_NAME"]
device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
try:
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
    )
except Exception:
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
    )
model.to(device)
model.eval()
print(f"[aux-holder] loaded {model_name} on {device}", flush=True)
while True:
    time.sleep(3600)
"""
    return [args.python_bin, "-c", code]


def run_monitored(
    label: str,
    cmd: list[str],
    env: dict[str, str],
    gpu_ids: list[str],
    args: argparse.Namespace,
    aux_model_name: str = "",
) -> dict:
    baseline = gpu_memory_mib(gpu_ids)
    peak = dict(baseline)
    stop_event = threading.Event()

    def sampler() -> None:
        while not stop_event.is_set():
            sample = gpu_memory_mib(gpu_ids)
            for gpu_id, value in sample.items():
                peak[gpu_id] = max(peak.get(gpu_id, 0), value)
            time.sleep(max(args.poll_seconds, 0.05))

    aux_proc: subprocess.Popen | None = None
    proc: subprocess.Popen | None = None
    thread = threading.Thread(target=sampler, daemon=True)
    print(f"[bench] {label}", flush=True)
    print_cmd(cmd, env)
    if args.dry_run:
        return {
            "label": label,
            "status": "dry_run",
            "returncode": 0,
            "wall_seconds": 0.0,
            "baseline_mib": baseline,
            "peak_mib": peak,
            "peak_delta_mib": {gpu_id: 0 for gpu_id in gpu_ids},
            "peak_total_mib": sum(peak.values()),
            "peak_delta_total_mib": 0,
        }
    start = time.perf_counter()
    returncode = 127
    thread.start()
    try:
        if aux_model_name:
            aux_env = os.environ.copy()
            aux_env.update(
                {
                    "CUDA_VISIBLE_DEVICES": args.aux_gpu,
                    "PYTORCH_CUDA_ALLOC_CONF": args.pytorch_cuda_alloc_conf,
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    "AUX_MODEL_NAME": aux_model_name,
                }
            )
            aux_cmd = aux_model_holder_cmd(args, aux_model_name)
            print_cmd(aux_cmd, aux_env)
            aux_proc = subprocess.Popen(aux_cmd, env=aux_env)
            time.sleep(max(args.aux_warmup_seconds, 0.0))
        proc = subprocess.Popen(cmd, env=env)
        returncode = proc.wait()
    finally:
        if aux_proc is not None and aux_proc.poll() is None:
            aux_proc.terminate()
            try:
                aux_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                aux_proc.kill()
        stop_event.set()
        thread.join(timeout=max(args.poll_seconds * 2, 1.0))
    wall = time.perf_counter() - start
    final_sample = gpu_memory_mib(gpu_ids)
    for gpu_id, value in final_sample.items():
        peak[gpu_id] = max(peak.get(gpu_id, 0), value)
    delta = {gpu_id: max(0, peak.get(gpu_id, 0) - baseline.get(gpu_id, 0)) for gpu_id in gpu_ids}
    return {
        "label": label,
        "status": "ok" if returncode == 0 else "error",
        "returncode": returncode,
        "wall_seconds": wall,
        "baseline_mib": baseline,
        "peak_mib": peak,
        "peak_delta_mib": delta,
        "peak_total_mib": sum(peak.get(gpu_id, 0) for gpu_id in gpu_ids),
        "peak_delta_total_mib": sum(delta.get(gpu_id, 0) for gpu_id in gpu_ids),
    }


def common_eval_args(args: argparse.Namespace) -> list[str]:
    parts = [
        "--dense_model",
        args.dense_model,
        "--dense_pooling",
        args.dense_pooling,
        "--sparse_model",
        args.sparse_model,
        "--reranker_model",
        args.reranker_model,
        "--granularity",
        str(args.granularity),
        "--umg_granularities",
        *[str(g) for g in args.umg_granularities],
        "--topk",
        str(args.topk),
        "--max_questions",
        str(args.sample_size),
        "--context_budget_tokens",
        str(args.context_budget_tokens),
        "--cache_dir",
        args.cache_dir,
        "--data_root",
        args.data_root,
        "--device",
        "cuda",
        "--dense_batch_size",
        str(args.dense_batch_size),
        "--splade_batch_size",
        str(args.splade_batch_size),
    ]
    if args.build_dense:
        parts.append("--build_dense")
    if args.build_sparse:
        parts.append("--build_sparse")
    return parts


def retrieval_cmd(args: argparse.Namespace, method: str, retrieval_dir: Path) -> list[str]:
    return [
        args.python_bin,
        "run_retrieval_eval.py",
        "--datasets",
        args.dataset,
        "--methods",
        method,
        *common_eval_args(args),
        "--output_dir",
        str(retrieval_dir),
    ]


def generation_cmd(args: argparse.Namespace, method: str, retrieval_dir: Path, generation_dir: Path) -> tuple[list[str], str]:
    cmd = [
        args.python_bin,
        "run_generation_eval.py",
        "--dataset",
        args.dataset,
        "--generator",
        args.generator,
        "--methods",
        method,
        *common_eval_args(args),
        "--retrieval_dir",
        str(retrieval_dir),
        "--output_dir",
        str(generation_dir),
        "--continue_on_error",
        "--pine_repo",
        args.pine_repo,
        "--ms_poe_repo",
        args.ms_poe_repo,
        "--ms_poe_impl",
        args.ms_poe_impl,
        "--ms_poe_apply_layers",
        args.ms_poe_apply_layers,
        "--ms_poe_head_type",
        args.ms_poe_head_type,
        "--ms_poe_compress_ratio_min",
        str(args.ms_poe_compress_ratio_min),
        "--ms_poe_compress_ratio_max",
        str(args.ms_poe_compress_ratio_max),
        "--ms_poe_min_prompt_tokens",
        str(args.ms_poe_min_prompt_tokens),
        "--replug_temperature",
        str(args.replug_temperature),
        "--replug_max_new_tokens",
        str(args.replug_max_new_tokens),
        "--replug_max_input_tokens",
        str(args.replug_max_input_tokens),
    ]
    visible = args.main_gpu
    if method == "longllmlingua":
        visible = f"{args.main_gpu},{args.aux_gpu}"
        cmd.extend(
            [
                "--llmlingua_device",
                "cuda:1",
                "--llmlingua_torch_dtype",
                args.llmlingua_torch_dtype,
                "--llmlingua_rate",
                str(args.llmlingua_rate),
                "--llmlingua_dynamic_ratio",
                str(args.llmlingua_dynamic_ratio),
                "--llmlingua_context_budget",
                args.llmlingua_context_budget,
            ]
        )
        if args.llmlingua_model:
            cmd.extend(["--llmlingua_model", args.llmlingua_model])
    return cmd, visible


def command_env(visible_gpu_ids: str, args: argparse.Namespace) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = visible_gpu_ids
    env["PYTORCH_CUDA_ALLOC_CONF"] = args.pytorch_cuda_alloc_conf
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env.setdefault("TRANSFORMERS_VERBOSITY", "error")
    return env


def read_retrieval_metrics(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return {
        "answer_recall_at_k": data.get("answer_recall_at_k", ""),
        "retrieval_complete": data.get("complete"),
        "retrieval_num_questions": data.get("num_questions", ""),
    }


def read_generation_metrics(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    metrics = data.get("generation_metrics") or {}
    return {
        "generation_complete": data.get("complete"),
        "exact_match": metrics.get("exact_match", ""),
        "f1": metrics.get("f1", ""),
        "generation_num_questions": data.get("num_questions", ""),
        "generation_error": data.get("error", ""),
    }


def phase_peak_value(phase: dict, gpu_id: str) -> int:
    return int((phase.get("peak_mib") or {}).get(gpu_id, 0))


def phase_delta_value(phase: dict, gpu_id: str) -> int:
    return int((phase.get("peak_delta_mib") or {}).get(gpu_id, 0))


def main() -> None:
    args = parse_args()
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    retrieval_dir = root / "retrieval"
    generation_root = root / "generation"
    summary_csv = root / "efficiency_summary.csv"
    summary_json = root / "efficiency_summary.json"
    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": args.dataset,
        "dense_model": args.dense_model,
        "dense_pooling": args.dense_pooling,
        "generator": args.generator,
        "sample_size": args.sample_size,
        "main_gpu": args.main_gpu,
        "aux_gpu": args.aux_gpu,
        "methods": args.methods,
        "umg_granularities": args.umg_granularities,
        "note": (
            "summarized_rag uses the repository's cached/extractive summary context. "
            "Set --summarized_aux_model to add an auxiliary summarizer model memory holder."
        ),
    }
    write_json(root / "efficiency_metadata.json", metadata)

    retrieval_sources = []
    for method in args.methods:
        source = retrieval_source_method(method)
        if source not in retrieval_sources:
            retrieval_sources.append(source)

    retrieval_phases: dict[str, dict] = {}
    for source in retrieval_sources:
        if source in {"no_rag", "lightrag"}:
            continue
        cmd = retrieval_cmd(args, source, retrieval_dir)
        env = command_env(args.main_gpu, args)
        retrieval_phases[source] = run_monitored(
            f"retrieval/{source}",
            cmd,
            env,
            [args.main_gpu],
            args,
        )

    rows: list[dict] = []
    for method in args.methods:
        source = retrieval_source_method(method)
        generation_dir = generation_root / method
        gen_cmd, visible = generation_cmd(args, method, retrieval_dir, generation_dir)
        gpu_ids = [args.main_gpu]
        aux_model = ""
        notes = []
        if method == "longllmlingua":
            gpu_ids = [args.main_gpu, args.aux_gpu]
            notes.append("LongLLMLingua compressor requested on aux GPU via --llmlingua_device cuda:1.")
        if method == "summarized_rag":
            notes.append("Current summarized_rag uses cached/extractive summaries.")
            if args.summarized_aux_model:
                gpu_ids = [args.main_gpu, args.aux_gpu]
                aux_model = args.summarized_aux_model
                notes.append(f"Aux summarizer memory holder loaded: {args.summarized_aux_model}.")
        env = command_env(visible, args)
        gen_phase = run_monitored(
            f"generation/{method}",
            gen_cmd,
            env,
            gpu_ids,
            args,
            aux_model_name=aux_model,
        )
        retrieval_phase = retrieval_phases.get(source, {})
        retrieval_path = retrieval_dir / f"{args.dataset}_{source}_retrieval.json"
        generation_path = generation_dir / f"{args.dataset}_{args.generator}_{method}.json"
        retrieval_metrics = read_retrieval_metrics(retrieval_path)
        generation_metrics = read_generation_metrics(generation_path)
        retrieval_seconds = float(retrieval_phase.get("wall_seconds") or 0.0)
        generation_seconds = float(gen_phase.get("wall_seconds") or 0.0)
        total_seconds = retrieval_seconds + generation_seconds
        retrieval_peak_total = int(retrieval_phase.get("peak_total_mib") or 0)
        generation_peak_total = int(gen_phase.get("peak_total_mib") or 0)
        peak_total = max(retrieval_peak_total, generation_peak_total)
        peak_delta_total = max(
            int(retrieval_phase.get("peak_delta_total_mib") or 0),
            int(gen_phase.get("peak_delta_total_mib") or 0),
        )
        status = "ok"
        if retrieval_phase.get("returncode", 0) != 0 or gen_phase.get("returncode", 0) != 0:
            status = "error"
        if generation_metrics.get("generation_complete") is False:
            status = "error"
            if generation_metrics.get("generation_error"):
                notes.append(str(generation_metrics["generation_error"]))
        row = {
            "method": method,
            "retrieval_source_method": source,
            "dataset": args.dataset,
            "dense_model": args.dense_model,
            "dense_pooling": args.dense_pooling,
            "generator": args.generator,
            "num_questions": args.sample_size,
            "status": status,
            "retrieval_wall_seconds": round(retrieval_seconds, 3),
            "generation_wall_seconds": round(generation_seconds, 3),
            "total_wall_seconds": round(total_seconds, 3),
            "seconds_per_question": round(total_seconds / max(args.sample_size, 1), 4),
            "retrieval_peak_total_mib": retrieval_peak_total,
            "generation_peak_total_mib": generation_peak_total,
            "peak_total_mib": peak_total,
            "peak_delta_total_mib": peak_delta_total,
            "peak_main_gpu_mib": max(phase_peak_value(retrieval_phase, args.main_gpu), phase_peak_value(gen_phase, args.main_gpu)),
            "peak_aux_gpu_mib": phase_peak_value(gen_phase, args.aux_gpu),
            "peak_delta_main_gpu_mib": max(
                phase_delta_value(retrieval_phase, args.main_gpu),
                phase_delta_value(gen_phase, args.main_gpu),
            ),
            "peak_delta_aux_gpu_mib": phase_delta_value(gen_phase, args.aux_gpu),
            "retrieval_returncode": retrieval_phase.get("returncode", ""),
            "generation_returncode": gen_phase.get("returncode", ""),
            "notes": " ".join(notes),
            **retrieval_metrics,
            **generation_metrics,
        }
        rows.append(row)
        write_csv(summary_csv, rows)
        write_json(summary_json, rows)
        print(
            "[bench-done] "
            f"{method}: status={status} total={row['total_wall_seconds']}s "
            f"peak_delta={row['peak_delta_total_mib']}MiB EM={row.get('exact_match', '')} F1={row.get('f1', '')}",
            flush=True,
        )

    write_csv(summary_csv, rows)
    write_json(summary_json, rows)
    print(f"[done] Wrote {summary_csv}")
    print(f"[done] Wrote {summary_json}")


if __name__ == "__main__":
    main()
