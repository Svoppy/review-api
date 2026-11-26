from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from reviewguard.analysis.ablation import build_ablation_rows
from reviewguard.training.splits import split_unified_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build an article-ready single-task vs multitask ablation summary "
            "from the existing multi-seed and statistical reports."
        )
    )
    parser.add_argument(
        "--multiseed-summary",
        type=Path,
        default=Path("reports/multiseed/pilot1k/summary.json"),
    )
    parser.add_argument(
        "--statistics-summary",
        type=Path,
        default=Path("reports/multiseed/pilot1k_statistics/statistics_summary.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/multiseed/pilot1k_ablation"),
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional exact corpus used to add a metadata-entity overlap audit.",
    )
    parser.add_argument("--split-seed", type=int, default=42)
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def task_heading(task: str) -> str:
    return "Sentiment" if task == "sentiment" else "Provenance"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _entity_sets(split: dict[str, list[dict[str, Any]]], field: str) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for split_name, records in split.items():
        entities = set()
        for record in records:
            value = str(record.get(field) or "").strip()
            source = str(record.get("source") or "unknown").strip()
            if value:
                # Identifiers are only comparable within the source that assigned them.
                entities.add(f"{source}\x1f{value}")
        result[split_name] = entities
    return result


def build_entity_overlap_audit(
    records: list[dict[str, Any]], *, split_seed: int
) -> dict[str, Any]:
    split = split_unified_records(records, random_state=split_seed)
    text_sets = {
        name: {
            " ".join(str(record.get("text") or "").casefold().split())
            for record in part
            if " ".join(str(record.get("text") or "").casefold().split())
        }
        for name, part in split.items()
    }
    entity_fields = {
        "product_or_hotel_id": "product_id",
        "user_id": "user_id",
    }
    pairs = (("train", "valid"), ("train", "test"), ("valid", "test"))
    pairwise: dict[str, Any] = {}
    for left, right in pairs:
        pair_name = f"{left}_vs_{right}"
        pairwise[pair_name] = {
            "normalized_text_overlap": len(text_sets[left] & text_sets[right]),
            "metadata_entity_overlap": {},
        }
        for entity_name, field in entity_fields.items():
            entity_sets = _entity_sets(split, field)
            shared = entity_sets[left] & entity_sets[right]
            pairwise[pair_name]["metadata_entity_overlap"][entity_name] = {
                "shared_source_scoped_entities": len(shared),
                "records_in_left_with_shared_entity": sum(
                    1
                    for record in split[left]
                    if str(record.get(field) or "").strip()
                    and f"{str(record.get('source') or 'unknown').strip()}\x1f{str(record.get(field)).strip()}" in shared
                ),
                "records_in_right_with_shared_entity": sum(
                    1
                    for record in split[right]
                    if str(record.get(field) or "").strip()
                    and f"{str(record.get('source') or 'unknown').strip()}\x1f{str(record.get(field)).strip()}" in shared
                ),
            }
    return {
        "split_seed": split_seed,
        "split_sizes": {name: len(part) for name, part in split.items()},
        "pairwise": pairwise,
        "interpretation": (
            "Exact normalized-text overlap and metadata-entity overlap are distinct. "
            "A shared product/hotel or user identifier indicates entity overlap, not by itself "
            "text duplication, train-test contamination, or proven leakage. Identifiers are "
            "compared only within source because namespaces may collide across datasets."
        ),
    }


def build_report(rows: list[dict[str, Any]], entity_audit: dict[str, Any] | None = None) -> str:
    lines = [
        "# Single-Task vs Multitask Ablation",
        "",
        "This report provides a descriptive comparison of the complete single-task and multitask training pipelines, alongside the classical baseline. Because the pipelines differ in training setup, the comparison does not isolate the encoder architecture alone.",
        "",
        "Here, provenance denotes the MAiDE-up dataset distinction between human-authored and AI-generated hotel reviews. It is not a general measure of truthfulness, deception, or review authenticity.",
        "",
        "## Summary Table",
        "",
        "| Task | Baseline Macro-F1 | Single-task Macro-F1 | Multitask Macro-F1 | Multitask vs Single-task | Multitask vs Baseline |",
        "|---|---:|---:|---:|---|---|",
    ]
    for row in rows:
        lines.append(
            "| "
            f"`{task_heading(row['task'])}` | "
            f"{row['baseline_macro_f1_mean']:.4f} +/- {row['baseline_macro_f1_std']:.4f} | "
            f"{row['single_task_macro_f1_mean']:.4f} +/- {row['single_task_macro_f1_std']:.4f} | "
            f"{row['multitask_macro_f1_mean']:.4f} +/- {row['multitask_macro_f1_std']:.4f} | "
            f"{row['multitask_vs_single_task_note']} | "
            f"{row['multitask_vs_baseline_note']} |"
        )

    lines.extend(["", "## Interpretation", ""])
    for row in rows:
        task = task_heading(row["task"])
        lines.append(f"### {task}")
        lines.append("")
        lines.append(
            "- "
            + (
                f"Baseline macro-F1: `{row['baseline_macro_f1_mean']:.4f} +/- {row['baseline_macro_f1_std']:.4f}`; "
                f"single-task macro-F1: `{row['single_task_macro_f1_mean']:.4f} +/- {row['single_task_macro_f1_std']:.4f}`; "
                f"multitask macro-F1: `{row['multitask_macro_f1_mean']:.4f} +/- {row['multitask_macro_f1_std']:.4f}`."
            )
        )
        lines.append(
            "- "
            + (
                f"Multitask vs single-task: `{row['multitask_vs_single_task_delta']:+.4f}` macro-F1; "
                f"{row['multitask_vs_single_task_note']}."
            )
        )
        lines.append(
            "- "
            + (
                f"Multitask vs baseline: `{row['multitask_vs_baseline_delta']:+.4f}` macro-F1; "
                f"{row['multitask_vs_baseline_note']}."
            )
        )
        lines.append(
            "- The paired comparison with the single-task Transformer is inconclusive under the reported test; this is not an equivalence or non-inferiority result. The gain over the classical baseline is a model-family comparison and does not establish positive transfer from multitask learning."
        )
        lines.append("")

    lines.extend(
        [
            "## Article-ready takeaway",
            "",
            "- Both Transformer variants outperform the classical baseline in the reported point estimates, with the multitask-vs-baseline paired comparisons statistically significant in this fixed test split.",
            "- The multitask model is numerically below the single-task model on both tasks; neither paired comparison is statistically decisive under the reported procedure.",
            "- The multitask and single-task point estimates are numerically close, but the reported tests do not establish equivalence, non-inferiority, or competitiveness. The comparison remains descriptive and conditional on this one split and the differing pipeline setups.",
            "",
        ]
    )
    if entity_audit is not None:
        lines.extend(
            [
                "## Split entity-overlap audit",
                "",
                f"The audit reconstructs the existing text-grouped split with seed `{entity_audit['split_seed']}` (sizes: "
                + ", ".join(f"{name}={size:,}" for name, size in entity_audit["split_sizes"].items())
                + "). It reports normalized-text overlap separately from source-scoped metadata identifiers.",
                "",
                "| Split pair | Normalized text overlap | Shared product/hotel identifiers | Shared user identifiers |",
                "|---|---:|---:|---:|",
            ]
        )
        for pair_name, payload in entity_audit["pairwise"].items():
            entities = payload["metadata_entity_overlap"]
            lines.append(
                f"| `{pair_name.replace('_vs_', ' vs ')}` | {payload['normalized_text_overlap']:,} | "
                f"{entities['product_or_hotel_id']['shared_source_scoped_entities']:,} | "
                f"{entities['user_id']['shared_source_scoped_entities']:,} |"
            )
        lines.extend(
            [
                "",
                "Shared product/hotel or user identifiers are metadata overlap, not exact-text overlap. They do not alone prove leakage or contamination; they motivate a separate entity-held-out evaluation. Identifiers are source-scoped and raw values are not emitted.",
                "",
                "The companion `scripts/create_group_heldout_splits.py` utility and `docs/group_heldout_evaluation_protocol.md` define an opt-in group-held-out evaluation. This is an evaluation-design artifact only; no model was trained or scored on such a split in this report.",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    multiseed_summary = json.loads(args.multiseed_summary.read_text(encoding="utf-8"))
    statistics_summary = json.loads(args.statistics_summary.read_text(encoding="utf-8"))

    rows = build_ablation_rows(
        multiseed_summary=multiseed_summary,
        pairwise_rows=[
            {
                "task": item["task"],
                "metric": metric_name,
                "model_a": item["model_a"],
                "model_b": item["model_b"],
                "observed_delta": metric_payload["observed_delta"],
                "ci_low": metric_payload["bootstrap_ci95"]["ci_low"],
                "ci_high": metric_payload["bootstrap_ci95"]["ci_high"],
                "p_value": metric_payload["approx_randomization_p_value"],
            }
            for item in statistics_summary["pairwise_comparisons"]
            for metric_name, metric_payload in item["metrics"].items()
        ],
    )

    entity_audit = None
    if args.input is not None:
        if not args.input.exists():
            raise FileNotFoundError(f"Input corpus does not exist: {args.input}")
        entity_audit = build_entity_overlap_audit(load_jsonl(args.input), split_seed=args.split_seed)
    payload = {
        "rows": rows,
        "source_multiseed_summary": str(args.multiseed_summary),
        "source_statistics_summary": str(args.statistics_summary),
        "entity_overlap_audit": entity_audit,
    }
    (args.output_dir / "task_ablation.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_csv(args.output_dir / "task_ablation.csv", rows)
    (args.output_dir / "task_ablation.md").write_text(
        build_report(rows, entity_audit) + "\n",
        encoding="utf-8",
    )

    print(f"Wrote ablation JSON to {args.output_dir / 'task_ablation.json'}")
    print(f"Wrote ablation CSV to {args.output_dir / 'task_ablation.csv'}")
    print(f"Wrote ablation report to {args.output_dir / 'task_ablation.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
