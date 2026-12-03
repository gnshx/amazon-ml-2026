#!/usr/bin/env python3
"""Fail-closed validation of source coverage and target-disjoint CV folds."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def validate_holdout_integrity(split_path, ground_truth_path, n_folds=5):
    assignments = json.loads(Path(split_path).read_text(encoding="utf-8"))
    if not isinstance(assignments, dict) or not assignments:
        raise ValueError("Split file must contain a nonempty source-to-fold object")
    bad = [source for source, fold in assignments.items() if type(fold) is not int or not 0 <= fold < n_folds]
    if bad:
        raise ValueError(f"Invalid fold assignments for {len(bad)} source IDs")

    seen_sources = set()
    target_folds = {}
    duplicates = 0
    missing = 0
    links = 0
    leaks = 0
    with open(ground_truth_path, newline="", encoding="utf-8") as handle:
        rows = csv.reader(handle, delimiter="\t")
        next(rows, None)
        for row in rows:
            if not row:
                continue
            source = row[0].strip()
            if not source or source in seen_sources:
                duplicates += 1
                continue
            seen_sources.add(source)
            fold = assignments.get(source)
            if fold is None:
                missing += 1
                continue
            for target in (item.strip() for item in (row[1] if len(row) > 1 else "").split(",")):
                if not target:
                    continue
                links += 1
                previous = target_folds.setdefault(target, fold)
                if previous != fold:
                    leaks += 1
    extra = len(assignments.keys() - seen_sources)
    if duplicates or missing or extra or leaks:
        raise ValueError(f"Invalid split: duplicate_sources={duplicates}, missing_sources={missing}, extra_sources={extra}, cross_fold_target_links={leaks}")
    return {
        "sources": len(seen_sources),
        "target_links": links,
        "unique_targets": len(target_folds),
        "fold_sizes": dict(sorted(Counter(assignments.values()).items())),
        "cross_fold_target_links": 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", default="dataset/train/cv_splits_5fold.json")
    parser.add_argument("--ground-truth", default="dataset/train/train_ground_truth.tsv")
    args = parser.parse_args()
    print(json.dumps(validate_holdout_integrity(args.splits, args.ground_truth), indent=2))


if __name__ == "__main__":
    main()
