
"""
GhaTrust P4_01 — Read-only evidence preflight.

Inspects a Paper 2 outputs directory or ZIP archive.
Does not fit models, change files, or use correctness labels
as predictive confidence.
"""

import argparse
import csv
import gzip
import io
import json
import re
import zipfile
from pathlib import Path


def normalize(name):
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def has_any(columns, names):
    return bool(set(columns) & set(names))


GROUP_FIELDS = {
    "group_id", "overlap_group", "overlap_group_id",
    "global_group_id", "component_id"
}
QUERY_FIELDS = {"query_id", "query_key", "query_index", "qid"}
LANG_FIELDS = {"language", "lang", "target_language"}
DIR_FIELDS = {"direction", "dir", "retrieval_direction"}
MODEL_FIELDS = {"method", "model", "model_id", "method_id"}
LABEL_FIELDS = {
    "top1_correct", "correct_top1", "success1",
    "success_at_1", "success_1", "is_correct",
    "text_success", "graph_success", "aligned_direct_success"
}
TOP1_FIELDS = {
    "top1_score", "score_top1", "best_score",
    "highest_score", "rank1_score"
}
TOP2_FIELDS = {
    "top2_score", "score_top2", "second_score",
    "rank2_score"
}
MARGIN_FIELDS = {
    "margin", "score_margin", "top1_top2_margin"
}
CANDIDATE_FIELDS = {
    "candidate_id", "candidate_key", "doc_id",
    "target_id", "candidate_index"
}
SCORE_FIELDS = {
    "score", "candidate_score", "similarity",
    "retrieval_score", "logit"
}


def inspect_header(name, stream):
    if name.lower().endswith(".gz"):
        stream = gzip.GzipFile(fileobj=stream, mode="rb")

    text = io.TextIOWrapper(
        stream, encoding="utf-8-sig", errors="replace",
        newline=""
    )
    delimiter = "\t" if name.lower().endswith(
        (".tsv", ".tsv.gz")
    ) else ","

    reader = csv.reader(text, delimiter=delimiter)
    header = next(reader, [])
    columns = [normalize(v) for v in header]

    group = has_any(columns, GROUP_FIELDS)
    query = has_any(columns, QUERY_FIELDS)
    language = has_any(columns, LANG_FIELDS)
    direction = has_any(columns, DIR_FIELDS)
    model = has_any(columns, MODEL_FIELDS)
    labels = has_any(columns, LABEL_FIELDS)

    top1 = has_any(columns, TOP1_FIELDS)
    top2 = has_any(columns, TOP2_FIELDS)
    margin = has_any(columns, MARGIN_FIELDS)

    long_form = (
        query
        and has_any(columns, CANDIDATE_FIELDS)
        and has_any(columns, SCORE_FIELDS)
    )

    score_evidence = bool((top1 and top2) or margin or long_form)

    return {
        "file": name,
        "columns": columns,
        "query_id": query,
        "group_id": group,
        "language": language,
        "direction": direction,
        "model_id": model,
        "correctness_label": labels,
        "top1_score": top1,
        "top2_score": top2,
        "margin": margin,
        "candidate_score_rows": long_form,
        "usable_score_evidence": score_evidence,
        "complete_identifier_evidence":
            group and query and language and direction,
    }


def is_table(name):
    return name.lower().endswith(
        (".csv", ".csv.gz", ".tsv", ".tsv.gz")
    )


def inspect_source(path):
    records = []
    binary_score_stores = []
    errors = []

    if path.is_dir():
        for file in sorted(path.rglob("*")):
            if not file.is_file():
                continue

            name = str(file.relative_to(path))

            if file.suffix.lower() in {".npy", ".npz", ".parquet"}:
                binary_score_stores.append(name)

            if not is_table(name):
                continue

            try:
                with file.open("rb") as stream:
                    records.append(inspect_header(name, stream))
            except Exception as exc:
                errors.append({
                    "file": name,
                    "error": str(exc)
                })

    elif zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                if info.is_dir():
                    continue

                name = info.filename

                if name.lower().endswith(
                    (".npy", ".npz", ".parquet")
                ):
                    binary_score_stores.append(name)

                if not is_table(name):
                    continue

                try:
                    with archive.open(info) as stream:
                        records.append(
                            inspect_header(name, stream)
                        )
                except Exception as exc:
                    errors.append({
                        "file": name,
                        "error": str(exc)
                    })
    else:
        raise ValueError(
            "Input must be an existing directory or ZIP archive."
        )

    return records, binary_score_stores, errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="P4_01_results")
    args = parser.parse_args()

    source = Path(args.input)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    if not source.exists():
        raise FileNotFoundError(source)

    records, binary_stores, errors = inspect_source(source)

    complete = [
        r for r in records
        if r["complete_identifier_evidence"]
    ]
    scores = [
        r for r in records
        if r["usable_score_evidence"]
    ]
    labels = [
        r for r in records
        if r["correctness_label"]
    ]

    directly_usable = [
        r for r in records
        if r["complete_identifier_evidence"]
        and r["usable_score_evidence"]
        and r["correctness_label"]
    ]

    if directly_usable:
        status = "SCORE_LEVEL_ANALYSIS_FEASIBLE"
    elif scores:
        status = "SCORE_EVIDENCE_REQUIRES_IDENTIFIER_JOIN"
    elif binary_stores:
        status = "POSSIBLE_BINARY_SCORE_STORE_NEEDS_INSPECTION"
    else:
        status = "CANDIDATE_SCORE_EXPORT_REQUIRED"

    summary = {
        "protocol": "GhaTrust_P4_01_v1",
        "source": str(source),
        "status": status,
        "tables_inspected": len(records),
        "files_with_complete_identifiers": len(complete),
        "files_with_correctness_labels": len(labels),
        "files_with_score_evidence": len(scores),
        "directly_usable_tables": [
            r["file"] for r in directly_usable
        ],
        "binary_score_stores": binary_stores,
        "read_errors": errors,
        "new_retrieval_experiment_executed": False,
        "confidence_model_trained": False,
        "risk_guarantee_established": False,
        "independent_linguistic_review": "PENDING",
    }

    (output / "P4_01_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    with (output / "P4_01_column_inventory.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "file", "columns", "has_group",
            "has_query", "has_language",
            "has_direction", "has_label",
            "has_score", "usable"
        ])
        for record in records:
            writer.writerow([
                record["file"],
                "|".join(record["columns"]),
                record["group_id"],
                record["query_id"],
                record["language"],
                record["direction"],
                record["correctness_label"],
                record["usable_score_evidence"],
                record in directly_usable,
            ])

    print(json.dumps(summary, indent=2))
    print("\nResults saved to:", output.resolve())


if __name__ == "__main__":
    main()
