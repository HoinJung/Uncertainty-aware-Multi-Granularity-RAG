#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import hashlib
import html
from pathlib import Path
from typing import Any

import numpy as np

from make_report import (
    DATASETS,
    DENSE_MODELS,
    GENERATION_METRICS,
    GENERATORS,
    PAPER_METHODS,
    SPARSE_MODELS,
    collect_dense_best,
    file_title,
    load_results,
    retrieval_source,
    row_result,
    sparse_candidates_for_method,
)
from umgprag.data import load_validation_data, records_with_gold_answer
from umgprag.metrics import exact_match, f1_score, normalize_answer


@dataclass(frozen=True)
class BootstrapStats:
    mean: float
    std: float
    original: float
    ci_low: float
    ci_high: float
    n: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a bootstrap mean/std HTML report from saved result JSONs.")
    parser.add_argument("--input_dir", default="results")
    parser.add_argument("--output", default="results/bootstrap_report.html")
    parser.add_argument("--data_root", default="kilt_data_processing")
    parser.add_argument(
        "--n_boot",
        type=int,
        default=0,
        help=(
            "Monte Carlo bootstrap resamples. Default 0 uses the exact bootstrap standard deviation "
            "of the sample mean under the empirical distribution, which is much faster and deterministic."
        ),
    )
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--include_incomplete", action="store_true")
    return parser.parse_args()


def answer_lookup(dataset: str, data_root: str) -> dict[str, str]:
    records = records_with_gold_answer(load_validation_data(dataset, data_root))
    out = {}
    for rec in records:
        qid = str(rec.get("id", ""))
        answer = ((rec.get("output") or [{}])[0].get("answer", "") or "").strip()
        if qid and answer:
            out[qid] = answer
    return out


def generation_arrays(obj: dict[str, Any], answers: dict[str, str]) -> dict[str, np.ndarray]:
    predictions = obj.get("predictions")
    if not isinstance(predictions, dict) or not predictions:
        return {}
    ems: list[float] = []
    f1s: list[float] = []
    ars: list[float] = []
    for qid, prediction in predictions.items():
        answer = answers.get(str(qid))
        if not answer:
            continue
        pred = str(prediction or "")
        ems.append(float(exact_match(pred, answer)))
        f1s.append(float(f1_score(pred, answer)))
        ars.append(float(bool(answer) and normalize_answer(answer) in normalize_answer(pred)))
    if not ems:
        return {}
    return {
        "exact_match": np.asarray(ems, dtype=np.float64),
        "f1": np.asarray(f1s, dtype=np.float64),
        "answer_recall_generation": np.asarray(ars, dtype=np.float64),
    }


def retrieval_arrays(obj: dict[str, Any]) -> dict[str, np.ndarray]:
    examples = obj.get("examples")
    if not isinstance(examples, list) or not examples:
        return {}
    hits = []
    for example in examples:
        if isinstance(example, dict) and "hit" in example:
            hits.append(float(example.get("hit") or 0.0))
    if not hits:
        return {}
    return {"answer_recall_at_k": np.asarray(hits, dtype=np.float64)}


def bootstrap(values: np.ndarray, n_boot: int, rng: np.random.Generator) -> BootstrapStats | None:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    n = int(values.size)
    if n <= 0:
        return None
    if n_boot <= 0:
        original = float(values.mean())
        std = float(values.std(ddof=0) / np.sqrt(n))
        ci_low = max(0.0, original - 1.96 * std)
        ci_high = min(1.0, original + 1.96 * std)
        return BootstrapStats(original, std, original, ci_low, ci_high, n)
    means = np.empty(int(n_boot), dtype=np.float64)
    for i in range(int(n_boot)):
        indices = rng.integers(0, n, size=n)
        means[i] = float(values[indices].mean())
    return BootstrapStats(
        mean=float(means.mean()),
        std=float(means.std(ddof=1)) if means.size > 1 else 0.0,
        original=float(values.mean()),
        ci_low=float(np.percentile(means, 2.5)),
        ci_high=float(np.percentile(means, 97.5)),
        n=n,
    )


class BootstrapCache:
    def __init__(self, data_root: str, n_boot: int, seed: int):
        self.data_root = data_root
        self.n_boot = n_boot
        self.seed = seed
        self._answers: dict[str, dict[str, str]] = {}
        self._arrays: dict[tuple[str, int], dict[str, np.ndarray]] = {}
        self._stats: dict[tuple[str, int, str], BootstrapStats | None] = {}

    def answers(self, dataset: str) -> dict[str, str]:
        if dataset not in self._answers:
            self._answers[dataset] = answer_lookup(dataset, self.data_root)
        return self._answers[dataset]

    def arrays(self, obj: dict[str, Any]) -> dict[str, np.ndarray]:
        dataset = str(obj.get("dataset", ""))
        key = (dataset, id(obj))
        if key in self._arrays:
            return self._arrays[key]
        if obj.get("generation_metrics") or obj.get("generator"):
            arrays = generation_arrays(obj, self.answers(dataset))
        else:
            arrays = retrieval_arrays(obj)
        self._arrays[key] = arrays
        return arrays

    def stat(self, result: tuple[Path, dict[str, Any]] | None, metric: str) -> BootstrapStats | None:
        if result is None:
            return None
        _path, obj = result
        dataset = str(obj.get("dataset", ""))
        key = (dataset, id(obj), metric)
        if key not in self._stats:
            values = self.arrays(obj).get(metric)
            if values is None:
                self._stats[key] = None
            else:
                seed_key = jsonable_key(dataset, obj.get("method"), obj.get("generator"), metric)
                seed_offset = int(hashlib.sha1(seed_key.encode("utf-8")).hexdigest()[:8], 16) % 1_000_000
                rng = np.random.default_rng(self.seed + seed_offset)
                self._stats[key] = bootstrap(values, self.n_boot, rng)
        return self._stats[key]


def jsonable_key(*parts: Any) -> str:
    return "|".join(str(part) for part in parts)


def fmt_stat(stat: BootstrapStats | None) -> str:
    if stat is None:
        return "&mdash;"
    return f"{stat.mean:.4f} &plusmn; {stat.std:.4f}"


def stat_title(result: tuple[Path, dict[str, Any]] | None, stat: BootstrapStats | None) -> str:
    base = file_title(result)
    if stat is None:
        return base
    suffix = (
        f"bootstrap n={stat.n}; original={stat.original:.6f}; "
        f"95% CI=[{stat.ci_low:.6f}, {stat.ci_high:.6f}]"
    )
    return f"{base} | {suffix}" if base else suffix


def metric_cell(stat: BootstrapStats | None, *, best: bool = False, title: str = "") -> str:
    safe_title = html.escape(title)
    if stat is None:
        if title and ("|" in title or "error" in title.lower()):
            return f'<td class="error" title="{safe_title}">error/no samples</td>'
        return f'<td class="missing" title="{safe_title}">pending</td>'
    cls = "metric best" if best else "metric"
    return f'<td class="{cls}" title="{safe_title}">{fmt_stat(stat)}</td>'


def stat_mean(stat: BootstrapStats | None) -> float | None:
    return stat.mean if stat is not None else None


def collect_dense_best_bootstrap(
    results: dict[tuple, tuple[Path, dict[str, Any]]],
    cache: BootstrapCache,
    dataset: str,
    dense_model: str,
) -> tuple[float | None, dict[tuple[str, str], float | None]]:
    retrieval_values = []
    generation_values = {(generator, metric): [] for generator, _ in GENERATORS for metric, _ in GENERATION_METRICS}
    for method, _label, _family in PAPER_METHODS:
        ret_method = retrieval_source(method)
        for sparse_model, _sparse_label in sparse_candidates_for_method(method):
            ret = row_result(
                results,
                task="retrieval",
                dataset=dataset,
                method=ret_method,
                dense_model=dense_model,
                sparse_model=sparse_model,
            )
            ret_stat = cache.stat(ret, "answer_recall_at_k")
            if ret_stat is not None:
                retrieval_values.append(ret_stat.mean)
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
                    gen_stat = cache.stat(gen, metric)
                    if gen_stat is not None:
                        generation_values[(generator, metric)].append(gen_stat.mean)
    best_retrieval = max(retrieval_values) if retrieval_values else None
    best_generation = {key: max(values) if values else None for key, values in generation_values.items()}
    return best_retrieval, best_generation


def render_splade_only_rows(results: dict[tuple, tuple[Path, dict[str, Any]]], cache: BootstrapCache, dataset: str) -> str:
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
        ret_stat = cache.stat(ret, "answer_recall_at_k")
        cells = [
            '<td class="retriever-label sparse-label">SPLADE-only</td>',
            '<td class="method-label">SPLADE-only</td>',
            f'<td class="sparse-model">{html.escape(sparse_label)}</td>',
            metric_cell(ret_stat, title=stat_title(ret, ret_stat)),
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
                stat = cache.stat(gen, metric)
                cells.append(metric_cell(stat, title=stat_title(gen, stat)))
        rows.append('<tr class="sparse-row">' + "".join(cells) + "</tr>")
    return "".join(rows)


def render_dense_rows(
    results: dict[tuple, tuple[Path, dict[str, Any]]],
    cache: BootstrapCache,
    dataset: str,
    dense_model: str,
    dense_label: str,
) -> str:
    best_retrieval, best_generation = collect_dense_best_bootstrap(results, cache, dataset, dense_model)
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
        ret_stat = cache.stat(ret, "answer_recall_at_k")
        cells = []
        if idx == 0:
            cells.append(f'<td class="retriever-label" rowspan="{len(row_specs)}">{html.escape(dense_label)}</td>')
        cells.append(f'<td class="method-label">{html.escape(method_label)}</td>')
        cells.append(f'<td class="sparse-model">{html.escape(sparse_label)}</td>')
        ret_mean = stat_mean(ret_stat)
        cells.append(
            metric_cell(
                ret_stat,
                best=ret_mean is not None and ret_mean == best_retrieval,
                title=stat_title(ret, ret_stat),
            )
        )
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
                stat = cache.stat(gen, metric)
                mean = stat_mean(stat)
                cells.append(
                    metric_cell(
                        stat,
                        best=mean is not None and mean == best_generation.get((generator, metric)),
                        title=stat_title(gen, stat),
                    )
                )
        rendered_rows.append("<tr>" + "".join(cells) + "</tr>")
    return "".join(rendered_rows)


def render_dataset_table(
    results: dict[tuple, tuple[Path, dict[str, Any]]],
    cache: BootstrapCache,
    dataset: str,
    dataset_label: str,
) -> str:
    body = [render_splade_only_rows(results, cache, dataset)]
    for dense_model, dense_label in DENSE_MODELS:
        body.append(render_dense_rows(results, cache, dataset, dense_model, dense_label))
    generator_headers = "".join(f"<th>{html.escape(label)}<br><span>mean &plusmn; std</span></th>" for _, label in GENERATION_METRICS)
    return f"""
  <section>
    <h2>{html.escape(dataset_label)}</h2>
    <table>
      <thead>
        <tr>
          <th rowspan="2">Retriever</th>
          <th rowspan="2">Method</th>
          <th rowspan="2">Sparse</th>
          <th rowspan="2">Retrieval AR@5<br><span>mean &plusmn; std</span></th>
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


def count_bootstrappable(results: dict[tuple, tuple[Path, dict[str, Any]]], cache: BootstrapCache) -> tuple[int, int]:
    total = 0
    bootstrappable = 0
    for _key, (_path, obj) in results.items():
        total += 1
        if cache.arrays(obj):
            bootstrappable += 1
    return total, bootstrappable


def render(
    results: dict[tuple, tuple[Path, dict[str, Any]]],
    cache: BootstrapCache,
    input_dir: Path,
    n_boot: int,
) -> str:
    sections = [render_dataset_table(results, cache, dataset, label) for dataset, label in DATASETS]
    total, bootstrappable = count_bootstrappable(results, cache)
    bootstrap_label = (
        "exact bootstrap standard deviation of the sample mean"
        if n_boot <= 0
        else f"{n_boot} Monte Carlo bootstrap resamples"
    )
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>UMGP-RAG Bootstrap Robustness Report</title>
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
    .note {{ color: var(--muted); margin: 0 0 18px; font-size: 13px; max-width: 1120px; line-height: 1.45; }}
    table {{
      border-collapse: collapse;
      width: 100%;
      table-layout: fixed;
      font-size: 12px;
      margin-bottom: 28px;
    }}
    th, td {{
      border: 1px solid var(--line);
      padding: 7px 8px;
      text-align: center;
      vertical-align: middle;
    }}
    th {{ background: var(--bg-soft); font-weight: 650; }}
    th span {{ color: var(--muted); font-size: 10px; font-weight: 500; }}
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
    .metric {{ font-variant-numeric: tabular-nums; white-space: nowrap; }}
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
  <h1>UMGP-RAG Bootstrap Robustness Report</h1>
  <p class="note">
    Source: {html.escape(str(input_dir))}. Generated: {html.escape(generated_at)}.
    Bootstrap mode: {html.escape(bootstrap_label)}. Each cell reports bootstrap mean &plusmn; standard deviation over question-level
    metric values. Retrieval uses per-question hit values from saved retrieval JSONs. Generation recomputes per-question
    EM/F1/answer-recall from saved predictions and gold answers. Loaded {total} result slots; {bootstrappable} had
    per-question samples available for bootstrapping. Hover cells for original metric value and 95% bootstrap interval.
  </p>
  {''.join(sections)}
</body>
</html>
"""


def main() -> None:
    args = parse_args()
    results = load_results(Path(args.input_dir), include_incomplete=args.include_incomplete)
    cache = BootstrapCache(data_root=args.data_root, n_boot=args.n_boot, seed=args.seed)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(render(results, cache, Path(args.input_dir), args.n_boot), encoding="utf-8")
    tmp.replace(out)
    total, bootstrappable = count_bootstrappable(results, cache)
    print(f"[done] Wrote {out} with {bootstrappable}/{total} bootstrappable result slots")


if __name__ == "__main__":
    main()
