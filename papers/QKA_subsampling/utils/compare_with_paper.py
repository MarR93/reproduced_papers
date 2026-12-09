"""Join reproduced grid tables with the paper's App. E result tables.

The paper values are parsed from the arXiv LaTeX source
(``data/QKA_subsampling/sources/arxiv_2401.02879v2_src/main.tex``), not typed
by hand, and written to ``results/paper_tables.csv``. For each reproduced
sweep table (``results/<sweep_name>/grid_table.csv``, from
``utils/aggregate_grid.py``) the script writes
``results/<sweep_name>/paper_comparison.csv`` and ``.md`` with, per
(ansatz, k, s): paper ROC AUC / F1 / speed-up next to the reproduced mean ± std
and speed-up. Paper full-kernel rows use k = m; reproduced full-kernel rows use
k = "full".

The paper reports one value per cell and no spread (LOG.md Q-SEEDS), so the
comparison column ``paper_within_2std`` only says whether the paper value lies
within mean ± 2 std of the five reproduced seeds; it is descriptive.

Usage (from the repository root)::

    .venv/bin/python papers/QKA_subsampling/utils/compare_with_paper.py e1_zz_spsa e4_coset_spsa ...
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_DIR.parents[1]
LATEX_SOURCE = (
    REPO_ROOT
    / "data"
    / "QKA_subsampling"
    / "sources"
    / "arxiv_2401.02879v2_src"
    / "main.tex"
)

# Caption fragment -> dataset key used in the sweep names.
CAPTION_DATASETS = (
    ("synthetic benchmarking dataset", "zz"),
    ("COSET dataset", "coset"),
    ("AF vs D dataset", "bracs_af_vs_d"),
    ("NBU vs AFD dataset", "bracs_nbu_vs_afd"),
)
OPTIMIZERS = ("SPSA", "ADAM", "GD")
FIELDS = [
    "dataset",
    "optimizer",
    "ansatz",
    "k",
    "s",
    "roc_auc",
    "f1",
    "queries",
    "speedup",
    "is_full_kernel",
]

logger = logging.getLogger("compare_with_paper")


def _clean(cell: str) -> str:
    cell = re.sub(r"\\textbf\{([^}]*)\}", r"\1", cell)
    cell = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", cell)
    return cell.replace("$", "").strip()


def _number(text: str) -> float:
    """Parse '0.9312', '1377696' or '2.01 x 10^8' / '2.01 x 10^{8}'."""
    match = re.fullmatch(r"([\d.]+)\s*x\s*10\^\{?(\d+)\}?", text)
    if match:
        return float(match.group(1)) * 10 ** int(match.group(2))
    return float(text)


def parse_paper_tables(source: Path) -> list[dict]:
    """Return one row per reported (dataset, optimizer, ansatz, k, s)."""
    text = source.read_text(encoding="utf-8")
    rows = []
    for block in re.findall(r"\\begin\{table\}(.*?)\\end\{table\}", text, re.S):
        caption = re.search(r"\\caption\{(.*?)\}\n", block, re.S)
        if caption is None or "Hardware" in caption.group(1):
            continue
        dataset = next(
            (key for fragment, key in CAPTION_DATASETS if fragment in caption.group(1)),
            None,
        )
        if dataset is None:
            continue
        caption_optimizer = next(
            (name for name in OPTIMIZERS if f"{name} Optimizer" in caption.group(1)),
            None,
        )
        for line in block.splitlines():
            if "\\\\" not in line or "&" not in line:
                continue
            cells = [_clean(cell) for cell in line.split("\\\\")[0].split("&")]
            if cells[0] in ("Ansatz", "Optimizer"):
                continue
            if caption_optimizer is None:
                optimizer, cells = cells[0], cells[1:]
            else:
                optimizer = caption_optimizer
            ansatz, k, s, roc, f1, queries, speedup = cells
            rows.append(
                {
                    "dataset": dataset,
                    "optimizer": optimizer,
                    "ansatz": ansatz,
                    "k": int(k),
                    "s": int(s),
                    "roc_auc": _number(roc),
                    "f1": _number(f1),
                    "queries": _number(queries),
                    "speedup": _number(speedup),
                    "is_full_kernel": "\\textbf" in line,
                }
            )
    if not rows:
        raise ValueError(f"no result tables parsed from {source}")
    return rows


def _sweep_key(sweep_name: str) -> tuple[str, str]:
    """('e1_zz_spsa' -> ('zz', 'SPSA')); PCam sweeps map to the BRACS task."""
    stem = re.sub(r"^e\d+_", "", sweep_name)
    stem = stem.replace("_pcam_reduced", "").replace("_pcam", "")
    dataset, optimizer = stem.rsplit("_", 1)
    return dataset, optimizer.upper()


def compare(sweep_name: str, paper_rows: list[dict]) -> list[dict]:
    dataset, optimizer = _sweep_key(sweep_name)
    paper = {
        (
            row["ansatz"],
            "full" if row["is_full_kernel"] else str(row["k"]),
            row["s"],
        ): row
        for row in paper_rows
        if row["dataset"] == dataset and row["optimizer"] == optimizer
    }
    if not paper:
        raise ValueError(f"no paper rows for dataset={dataset} optimizer={optimizer}")
    table_path = PAPER_DIR / "results" / sweep_name / "grid_table.csv"
    with table_path.open(encoding="utf-8") as handle:
        reproduced = [
            row for row in csv.DictReader(handle) if row["arm"] == "trained_at_stop"
        ]
    joined = []
    for row in reproduced:
        key = (row["ansatz"], row["k"], int(row["s"]))
        paper_row = paper.get(key)
        entry = {
            "ansatz": row["ansatz"],
            "k": row["k"],
            "s": row["s"],
            "seeds": row["completed_runs"],
            "roc_auc_mean": float(row["roc_auc_mean"]),
            "roc_auc_std": float(row["roc_auc_std"]),
            "f1_mean": float(row["f1_weighted_mean"]),
            "f1_std": float(row["f1_weighted_std"]),
            "speedup": float(row["speedup_mean_ratio"])
            if row["speedup_mean_ratio"]
            else 1.0,
            "verdict_vs_full": row["verdict_vs_full"],
        }
        if paper_row is not None:
            entry.update(
                paper_roc_auc=paper_row["roc_auc"],
                paper_f1=paper_row["f1"],
                paper_speedup=paper_row["speedup"],
                paper_roc_within_2std=abs(paper_row["roc_auc"] - entry["roc_auc_mean"])
                <= 2 * entry["roc_auc_std"],
                paper_f1_within_2std=abs(paper_row["f1"] - entry["f1_mean"])
                <= 2 * entry["f1_std"],
            )
        joined.append(entry)
    return joined


def write_comparison(sweep_name: str, rows: list[dict]) -> None:
    output_dir = PAPER_DIR / "results" / sweep_name
    columns = list(rows[0].keys() | set().union(*(row.keys() for row in rows)))
    order = [
        "ansatz",
        "k",
        "s",
        "seeds",
        "paper_roc_auc",
        "roc_auc_mean",
        "roc_auc_std",
        "paper_roc_within_2std",
        "paper_f1",
        "f1_mean",
        "f1_std",
        "paper_f1_within_2std",
        "paper_speedup",
        "speedup",
        "verdict_vs_full",
    ]
    columns = [name for name in order if name in columns]
    with (output_dir / "paper_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    def show(row):
        def value(name, digits=3):
            item = row.get(name, "")
            return f"{item:.{digits}f}" if isinstance(item, float) else str(item)

        return [
            row["ansatz"],
            row["k"],
            row["s"],
            value("paper_roc_auc"),
            f"{row['roc_auc_mean']:.3f} ± {row['roc_auc_std']:.3f}",
            value("paper_f1"),
            f"{row['f1_mean']:.3f} ± {row['f1_std']:.3f}",
            value("paper_speedup", 1),
            value("speedup", 1),
            row["verdict_vs_full"],
        ]

    header = [
        "ansatz",
        "k",
        "s",
        "paper ROC AUC",
        "reproduced ROC AUC",
        "paper F1",
        "reproduced F1",
        "paper speed-up",
        "reproduced speed-up",
        "verdict vs full (ours)",
    ]
    lines = [
        f"# {sweep_name}: paper (one value per cell) vs reproduction (mean ± std over seeds)",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
    ]
    lines += ["| " + " | ".join(show(row)) + " |" for row in rows]
    (output_dir / "paper_comparison.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "sweeps", nargs="+", help="Sweep names, e.g. e1_zz_spsa e4_coset_spsa"
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    paper_rows = parse_paper_tables(LATEX_SOURCE)
    results_dir = PAPER_DIR / "results"
    results_dir.mkdir(exist_ok=True)
    with (results_dir / "paper_tables.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(paper_rows)
    logger.info(
        "PAPER_TABLES_WRITTEN | rows=%d | path=%s",
        len(paper_rows),
        results_dir / "paper_tables.csv",
    )
    for sweep_name in args.sweeps:
        rows = compare(sweep_name, paper_rows)
        write_comparison(sweep_name, rows)
        logger.info(
            "COMPARISON_WRITTEN | sweep=%s | rows=%d | matched=%d",
            sweep_name,
            len(rows),
            sum("paper_roc_auc" in row for row in rows),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
