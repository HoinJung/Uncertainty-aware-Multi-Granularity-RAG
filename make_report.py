#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
import html
import json
import os
from pathlib import Path
from typing import Any


DATASETS = [("nq", "NQ"), ("hotpotqa", "HotpotQA")]
GENERATORS = [("qwen", "Qwen Generator"), ("llama", "Llama Generator")]
GENERATION_METRICS = [
    ("exact_match", "EM"),
    ("f1", "F1"),
    ("answer_recall_generation", "AR"),
]
DENSE_MODELS = [
    ("bert", "BERT"),
    ("bge-m3", "BGE-M3"),
    ("qwen", "Qwen3-Embed"),
]
SPARSE_MODELS = [
    ("naver/splade-cocondenser-ensembledistil", "SPLADE"),
    ("naver/splade-v3", "SPLADE-v3"),
]
SPARSE_DEPENDENT_METHODS = {
    "splade_only",
    "simple_hybrid",
    "umg",
    "umgp",
}
POST_RETRIEVAL_METHODS = {
    "summarized_rag",
    "longllmlingua",
    "ms_poe",
    "ms_poe_fixed",
    "pine",
    "replug",
    "lightrag",
}
RETRIEVAL_SOURCE = {
    "summarized_rag": "standard_rag",
    "longllmlingua": "standard_rag",
    "ms_poe": "standard_rag",
    "ms_poe_fixed": "standard_rag",
    "pine": "standard_rag",
    "replug": "standard_rag",
    "lightrag": "lightrag",
}
PAPER_METHODS = [
    ("standard_rag", "Standard RAG", "dense"),
    ("summarized_rag", "Summarized RAG", "dense"),
    ("longrag", "LongRAG", "dense"),
    ("longllmlingua", "LongLLMLingua", "dense"),
    ("ms_poe", "Ms-PoE", "dense"),
    ("ms_poe_fixed", "Ms-PoE Fixed", "dense"),
    ("pine", "PINE", "dense"),
    ("replug", "REPLUG", "dense"),
    ("lightrag", "LightRAG", "dense"),
    ("simple_hybrid", "Simple Hybrid", "sparse"),
    ("umg", "UMG", "sparse"),
    ("umgp", "UMGP", "sparse"),
]
CURRENT_MS_POE_IMPL_VERSIONS = {"bair_position_hook_v3_len8192"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a paper-style HTML report from experiment JSON files.")
    parser.add_argument("--input_dir", default="results")
    parser.add_argument("--output", default="results/full_report.html")
    parser.add_argument(
        "--method_preset",
        choices=["hybrid", "comparison", "all"],
        default="all",
        help="Kept for backward compatibility; the paper-style report always integrates all known methods.",
    )
    parser.add_argument("--group_by_sparse_model", action="store_true", help="Kept for backward compatibility.")
    parser.add_argument(
        "--include_incomplete",
        action="store_true",
        help="Allow legacy files without complete=true when no complete result exists for the same slot.",
    )
    return parser.parse_args()


def iter_json_files(root: Path):
    skip_dirs = {"compressed_contexts", "lightrag_db", "__pycache__"}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in skip_dirs and not d.startswith(".") and not d.startswith("smoke")
        )
        for filename in sorted(filenames):
            if filename.endswith(".json"):
                yield Path(dirpath) / filename


def iter_result_objects(root: Path):
    for path in iter_json_files(root):
        if (
            "compressed_contexts" in path.parts
            or "lightrag_db" in path.parts
            or any(part.startswith("smoke") for part in path.parts)
        ):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        objects = data if isinstance(data, list) else [data]
        for obj in objects:
            if not isinstance(obj, dict) or ("method" not in obj and "error" not in obj):
                continue
            if obj.get("method") in {"ms_poe", "ms_poe_fixed"}:
                method_config = obj.get("method_config") or {}
                if method_config.get("ms_poe_impl_version") not in CURRENT_MS_POE_IMPL_VERSIONS:
                    continue
            is_generation = bool(obj.get("generation_metrics")) or bool(obj.get("generator"))
            is_retrieval = "answer_recall_at_k" in obj or "examples" in obj
            if is_generation or is_retrieval or obj.get("error"):
                yield path, obj


def task_of(obj: dict[str, Any]) -> str:
    if obj.get("generation_metrics") or obj.get("generator"):
        return "generation"
    return "retrieval"


def result_key(obj: dict[str, Any]) -> tuple:
    return (
        task_of(obj),
        obj.get("dataset", ""),
        obj.get("generator", ""),
        obj.get("method", ""),
        obj.get("dense_model", ""),
        obj.get("dense_pooling", ""),
        obj.get("sparse_model", ""),
        obj.get("topk", ""),
        obj.get("num_questions", ""),
    )


def priority(path: Path, obj: dict[str, Any]) -> tuple:
    complete = 1 if obj.get("complete") is True else 0
    error_free = 0 if obj.get("error") else 1
    direct_file = 0 if path.name.startswith("summary") else 1
    parts = set(path.parts)
    path_score = 2 if {"full", "full_splade_v3", "comparisons"} & parts else 1
    try:
        mtime = path.stat().st_mtime
    except OSError:
        mtime = 0.0
    return (complete, error_free, direct_file, path_score, mtime)


def load_results(root: Path, include_incomplete: bool) -> dict[tuple, tuple[Path, dict[str, Any]]]:
    best: dict[tuple, tuple[Path, dict[str, Any]]] = {}
    for path, obj in iter_result_objects(root):
        is_complete = obj.get("complete") is True
        if not is_complete and not include_incomplete and not obj.get("error"):
            continue
        key = result_key(obj)
        current = best.get(key)
        if current is None or priority(path, obj) > priority(current[0], current[1]):
            best[key] = (path, obj)
    return best


def find_result(
    results: dict[tuple, tuple[Path, dict[str, Any]]],
    *,
    task: str,
    dataset: str,
    method: str,
    dense_model: str | None = None,
    generator: str = "",
    sparse_model: str | None = None,
) -> tuple[Path, dict[str, Any]] | None:
    matches = []
    for key, value in results.items():
        key_task, key_dataset, key_generator, key_method, key_dense, _pooling, key_sparse, *_ = key
        if key_task != task or key_dataset != dataset or key_generator != generator or key_method != method:
            continue
        if dense_model is not None and key_dense != dense_model:
            continue
        if sparse_model is not None and key_sparse != sparse_model:
            continue
        matches.append(value)
    if not matches:
        return None
    return max(matches, key=lambda item: priority(item[0], item[1]))


def retrieval_source(method: str) -> str:
    return RETRIEVAL_SOURCE.get(method, method)


def sparse_candidates_for_method(method: str) -> list[tuple[str, str]]:
    if method in SPARSE_DEPENDENT_METHODS:
        return SPARSE_MODELS
    return [("", "-")]


def retrieval_value(result: tuple[Path, dict[str, Any]] | None) -> float | None:
    if result is None:
        return None
    value = result[1].get("answer_recall_at_k")
    return float(value) if value not in ("", None) else None


def generation_metric_value(result: tuple[Path, dict[str, Any]] | None, metric_name: str) -> float | None:
    if result is None:
        return None
    metrics = result[1].get("generation_metrics") or {}
    value = metrics.get(metric_name)
    return float(value) if value not in ("", None) else None


def fmt(value: float | None) -> str:
    if value is None:
        return "&mdash;"
    return f"{value:.4f}"


def file_title(result: tuple[Path, dict[str, Any]] | None) -> str:
    if result is None:
        return ""
    path, obj = result
    status = "complete" if obj.get("complete") is True else "legacy/incomplete"
    error = obj.get("error")
    suffix = f" | {error}" if error else ""
    return f"{status}: {path}{suffix}"


def metric_cell(value: float | None, *, best: bool = False, title: str = "") -> str:
    safe_title = html.escape(title)
    if value is None:
        if title and ("|" in title or "error" in title.lower()):
            return f'<td class="error" title="{safe_title}">error</td>'
        return f'<td class="missing" title="{safe_title}">pending</td>'
    cls = "metric best" if best else "metric"
    return f'<td class="{cls}" title="{safe_title}">{fmt(value)}</td>'


def row_result(
    results: dict[tuple, tuple[Path, dict[str, Any]]],
    *,
    task: str,
    dataset: str,
    method: str,
    dense_model: str | None,
    sparse_model: str,
    generator: str = "",
) -> tuple[Path, dict[str, Any]] | None:
    use_sparse = sparse_model or None
    return find_result(
        results,
        task=task,
        dataset=dataset,
        method=method,
        dense_model=dense_model,
        sparse_model=use_sparse,
        generator=generator,
    )


def collect_dense_best(
    results: dict[tuple, tuple[Path, dict[str, Any]]],
    dataset: str,
    dense_model: str,
) -> tuple[float | None, dict[tuple[str, str], float | None]]:
    retrieval_values = []
    generation_values = {(generator, metric): [] for generator, _ in GENERATORS for metric, _ in GENERATION_METRICS}

    for method, _label, _family in PAPER_METHODS:
        ret_method = retrieval_source(method)
        for sparse_model, _sparse_label in sparse_candidates_for_method(method):
            ret = retrieval_value(
                row_result(
                    results,
                    task="retrieval",
                    dataset=dataset,
                    method=ret_method,
                    dense_model=dense_model,
                    sparse_model=sparse_model,
                )
            )
            if ret is not None:
                retrieval_values.append(ret)
            for generator, _ in GENERATORS:
                gen = row_result(
                    results,
                    task="generation",
                    dataset=dataset,
                    method=method,
                    dense_model=dense_model,
                    sparse_model=sparse_model,
                    generator=generator,
                )
                for metric, _ in GENERATION_METRICS:
                    value = generation_metric_value(gen, metric)
                    if value is not None:
                        generation_values[(generator, metric)].append(value)

    best_retrieval = max(retrieval_values) if retrieval_values else None
    best_generation = {key: max(values) if values else None for key, values in generation_values.items()}
    return best_retrieval, best_generation


def render_splade_only_rows(results: dict[tuple, tuple[Path, dict[str, Any]]], dataset: str) -> str:
    rows = []
    for sparse_model, sparse_label in SPARSE_MODELS:
        ret = row_result(
            results,
            task="retrieval",
            dataset=dataset,
            method="splade_only",
            dense_model=None,
            sparse_model=sparse_model,
        )
        cells = [
            '<td class="retriever-label sparse-label">SPLADE-only</td>',
            '<td class="method-label">SPLADE-only</td>',
            f'<td class="sparse-model">{html.escape(sparse_label)}</td>',
            metric_cell(retrieval_value(ret), title=file_title(ret)),
        ]
        for generator, _ in GENERATORS:
            gen = row_result(
                results,
                task="generation",
                dataset=dataset,
                method="splade_only",
                dense_model=None,
                sparse_model=sparse_model,
                generator=generator,
            )
            for metric, _ in GENERATION_METRICS:
                cells.append(metric_cell(generation_metric_value(gen, metric), title=file_title(gen)))
        rows.append('<tr class="sparse-row">' + "".join(cells) + "</tr>")
    return "".join(rows)


def render_dense_rows(results: dict[tuple, tuple[Path, dict[str, Any]]], dataset: str, dense_model: str, dense_label: str) -> str:
    best_retrieval, best_generation = collect_dense_best(results, dataset, dense_model)
    rendered_rows = []
    row_specs = []
    for method, method_label, _family in PAPER_METHODS:
        for sparse_model, sparse_label in sparse_candidates_for_method(method):
            row_specs.append((method, method_label, sparse_model, sparse_label))

    for idx, (method, method_label, sparse_model, sparse_label) in enumerate(row_specs):
        ret_method = retrieval_source(method)
        ret = row_result(
            results,
            task="retrieval",
            dataset=dataset,
            method=ret_method,
            dense_model=dense_model,
            sparse_model=sparse_model,
        )
        cells = []
        if idx == 0:
            cells.append(f'<td class="retriever-label" rowspan="{len(row_specs)}">{html.escape(dense_label)}</td>')
        cells.append(f'<td class="method-label">{html.escape(method_label)}</td>')
        cells.append(f'<td class="sparse-model">{html.escape(sparse_label)}</td>')
        ret_value = retrieval_value(ret)
        cells.append(metric_cell(ret_value, best=ret_value is not None and ret_value == best_retrieval, title=file_title(ret)))

        for generator, _ in GENERATORS:
            gen = row_result(
                results,
                task="generation",
                dataset=dataset,
                method=method,
                dense_model=dense_model,
                sparse_model=sparse_model,
                generator=generator,
            )
            for metric, _ in GENERATION_METRICS:
                value = generation_metric_value(gen, metric)
                cells.append(
                    metric_cell(
                        value,
                        best=value is not None and value == best_generation.get((generator, metric)),
                        title=file_title(gen),
                    )
                )
        rendered_rows.append("<tr>" + "".join(cells) + "</tr>")
    return "".join(rendered_rows)


def render_dataset_table(results: dict[tuple, tuple[Path, dict[str, Any]]], dataset: str, dataset_label: str) -> str:
    body = [render_splade_only_rows(results, dataset)]
    for dense_model, dense_label in DENSE_MODELS:
        body.append(render_dense_rows(results, dataset, dense_model, dense_label))
    generator_headers = "".join(f"<th>{html.escape(label)}</th>" for _, label in GENERATION_METRICS)
    return f"""
  <section>
    <h2>{html.escape(dataset_label)}</h2>
    <table>
      <thead>
        <tr>
          <th rowspan="2">Retriever</th>
          <th rowspan="2">Method</th>
          <th rowspan="2">Sparse</th>
          <th rowspan="2">Retrieval AR@5</th>
          <th colspan="3">Qwen Generator</th>
          <th colspan="3">Llama Generator</th>
        </tr>
        <tr>
          {generator_headers}
          {generator_headers}
        </tr>
      </thead>
      <tbody>
        {''.join(body)}
      </tbody>
    </table>
  </section>
"""


def render(results: dict[tuple, tuple[Path, dict[str, Any]]], input_dir: Path) -> str:
    sections = [render_dataset_table(results, dataset, label) for dataset, label in DATASETS]
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>UMGP-RAG Full Report</title>
  <style>
    :root {{
      color-scheme: light;
      --line: #d8dee8;
      --muted: #657083;
      --text: #17202c;
      --bg-soft: #f6f8fb;
      --best-bg: #e9f7ef;
      --best-line: #1f9d55;
      --sparse-bg: #fbf7e8;
      --method-bg: #fbfcfe;
    }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      margin: 28px;
      color: var(--text);
      background: white;
    }}
    h1 {{ font-size: 24px; margin: 0 0 6px; }}
    h2 {{ font-size: 22px; margin: 30px 0 10px; padding-top: 18px; border-top: 3px solid #cbd5e1; }}
    .note {{ color: var(--muted); margin: 0 0 18px; font-size: 13px; max-width: 1080px; }}
    table {{
      border-collapse: collapse;
      width: 100%;
      table-layout: fixed;
      font-size: 12.5px;
      margin-bottom: 28px;
    }}
    th, td {{
      border: 1px solid var(--line);
      padding: 7px 8px;
      text-align: center;
      vertical-align: middle;
    }}
    th {{ background: var(--bg-soft); font-weight: 650; }}
    .retriever-label {{
      text-align: left;
      font-weight: 700;
      background: #fff;
      width: 110px;
    }}
    .method-label {{
      text-align: left;
      font-weight: 600;
      background: var(--method-bg);
      width: 135px;
    }}
    .sparse-model {{
      width: 88px;
      color: #334155;
      font-weight: 600;
    }}
    .sparse-row td {{ background: var(--sparse-bg); }}
    .sparse-label {{ font-size: 12px; }}
    .metric {{ font-variant-numeric: tabular-nums; }}
    .best {{
      background: var(--best-bg) !important;
      box-shadow: inset 0 0 0 2px var(--best-line);
      font-weight: 700;
    }}
    .missing {{ color: #98a2b3; font-style: italic; background: #fcfcfd; }}
    .error {{ color: #b42318; font-weight: 700; background: #fff1f0; }}
  </style>
</head>
<body>
  <h1>UMGP-RAG Full Report</h1>
  <p class="note">
    Source: {html.escape(str(input_dir))}. Generated: {html.escape(generated_at)}.
    Each dataset is one table. Sparse-dependent methods are split by
    SPLADE version. Post-retrieval comparison methods use their corresponding dense standard retrieval.
    Best values are highlighted within each dense retriever block across methods and sparse variants.
  </p>
  {''.join(sections)}
</body>
</html>
"""


def main() -> None:
    args = parse_args()
    results = load_results(Path(args.input_dir), include_incomplete=args.include_incomplete)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(render(results, Path(args.input_dir)), encoding="utf-8")
    tmp.replace(out)
    print(f"[done] Wrote {out} with {len(results)} result slots")


if __name__ == "__main__":
    main()
