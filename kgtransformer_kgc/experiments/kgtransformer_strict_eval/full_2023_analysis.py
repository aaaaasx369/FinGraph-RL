#!/usr/bin/env python3

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

NUM_RELATIONS = 19


def resolve(path):
    p = Path(path).expanduser()
    return p if p.is_absolute() else ROOT / p


def read_csv(path):
    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as f:
        return list(csv.DictReader(f))


def prepare(args):
    from unified_event_memory.kgtransformer_event_loader import (
        UnifiedTemporalLoader,
    )

    loader = UnifiedTemporalLoader()

    try:
        sql = """
            SELECT event_id, available_at
            FROM events
            WHERE substr(available_at, 1, 10) >= ?
              AND substr(available_at, 1, 10) <= ?
            ORDER BY available_at, event_id
        """

        ids = set()
        output_rows = []
        days = Counter()

        for row in loader.con.execute(
            sql,
            (args.start, args.end),
        ):
            eid = str(row["event_id"])
            date = str(row["available_at"])[:10]

            if eid in ids:
                raise RuntimeError(
                    f"Duplicate event ID: {eid}"
                )

            ids.add(eid)
            days[date] += 1

            output_rows.append({
                "event_id": eid,
                "date": date,
            })

        if not output_rows:
            raise RuntimeError(
                "No test events found in selected period"
            )

        path = resolve(args.targets)
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with path.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["event_id", "date"],
            )
            writer.writeheader()
            writer.writerows(output_rows)

        print("=" * 74)
        print("FULL YEAR 2023 TARGET PREPARATION")
        print("=" * 74)
        print("Start:", args.start)
        print("End:", args.end)
        print("Total target events:", len(ids))
        print("Event dates:", len(days))
        print("Single-event dates:", sum(
            count == 1
            for count in days.values()
        ))
        print("Largest event day:", max(days.values()))
        print("Target CSV:", path)
        print("[PASS] Every selected event has a unique ID")

    finally:
        loader.close()


def classification(rows, pred_col):
    confusion = [
        [0] * NUM_RELATIONS
        for _ in range(NUM_RELATIONS)
    ]

    for row in rows:
        gold = int(row["relation_id"])
        pred = int(row[pred_col])

        if not (
            0 <= gold < NUM_RELATIONS
            and 0 <= pred < NUM_RELATIONS
        ):
            raise RuntimeError(
                f"Invalid relation ID: {gold}, {pred}"
            )

        confusion[gold][pred] += 1

    per_class = []

    for r in range(NUM_RELATIONS):
        tp = confusion[r][r]
        support = sum(confusion[r])
        predicted = sum(
            confusion[i][r]
            for i in range(NUM_RELATIONS)
        )

        precision = (
            tp / predicted
            if predicted else 0.0
        )

        recall = (
            tp / support
            if support else 0.0
        )

        f1 = (
            2 * precision * recall
            / (precision + recall)
            if precision + recall else 0.0
        )

        per_class.append({
            "relation_id": r,
            "support": support,
            "predicted": predicted,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

    observed = [
        x for x in per_class
        if x["support"] > 0
    ]

    correct = sum(
        confusion[i][i]
        for i in range(NUM_RELATIONS)
    )

    n = len(rows)

    return {
        "Accuracy": correct / n,
        "Correct": correct,
        "Macro-F1-19": (
            sum(x["f1"] for x in per_class)
            / NUM_RELATIONS
        ),
        "Macro-F1-Observed": (
            sum(x["f1"] for x in observed)
            / len(observed)
            if observed else 0.0
        ),
        "Weighted-F1": (
            sum(
                x["f1"] * x["support"]
                for x in per_class
            ) / n
        ),
        "ObservedClasses": len(observed),
        "PerClass": per_class,
        "ConfusionMatrix": confusion,
    }


def ranking(rows, field):
    ranks = [int(row[field]) for row in rows]

    if any(r < 1 for r in ranks):
        raise RuntimeError(
            f"Invalid ranking values in {field}"
        )

    n = len(ranks)

    return {
        "N": n,
        "MRR": sum(1 / r for r in ranks) / n,
        "Hits@1": sum(r <= 1 for r in ranks) / n,
        "Hits@5": sum(r <= 5 for r in ranks) / n,
        "Hits@10": sum(r <= 10 for r in ranks) / n,
        "MeanRank": sum(ranks) / n,
    }


def metrics(rows):
    tail = ranking(rows, "tail_rank")
    relation = ranking(rows, "relation_rank")
    native = ranking(
        rows,
        "native_relation_rank",
    )

    relation.update(
        classification(
            rows,
            "relation_pred_id",
        )
    )

    native.update(
        classification(
            rows,
            "native_relation_pred_id",
        )
    )

    return {
        "tail": tail,
        "relation": relation,
        "native_relation": native,
    }


def print_task(label, result, classification_task):
    print()
    print(label)
    print("-" * 72)

    print(f"N                  : {result['N']}")
    print(f"MRR                : {result['MRR']:.6f}")
    print(f"Hits@1             : {result['Hits@1']:.4%}")
    print(f"Hits@5             : {result['Hits@5']:.4%}")
    print(f"Hits@10            : {result['Hits@10']:.4%}")
    print(f"Mean Rank          : {result['MeanRank']:.2f}")

    if classification_task:
        print(
            f"Accuracy           : "
            f"{result['Accuracy']:.4%}"
        )
        print(
            f"Correct            : "
            f"{result['Correct']}/{result['N']}"
        )
        print(
            f"Macro-F1 (19)      : "
            f"{result['Macro-F1-19']:.6f}"
        )
        print(
            f"Macro-F1 (observed): "
            f"{result['Macro-F1-Observed']:.6f}"
        )
        print(
            f"Weighted-F1        : "
            f"{result['Weighted-F1']:.6f}"
        )
        print(
            f"Observed Relations : "
            f"{result['ObservedClasses']}/19"
        )


def report(args):
    results_path = resolve(args.results)
    targets_path = resolve(args.targets)

    rows = read_csv(results_path)
    targets = read_csv(targets_path)

    expected_ids = [
        str(x["event_id"])
        for x in targets
    ]

    result_ids = [
        str(x["event_id"])
        for x in rows
    ]

    if not expected_ids:
        raise RuntimeError("Empty target list")

    if len(expected_ids) != len(set(expected_ids)):
        raise RuntimeError(
            "Duplicate target IDs in target list"
        )

    if len(result_ids) != len(set(result_ids)):
        raise RuntimeError(
            "Duplicate evaluated target IDs"
        )

    expected_set = set(expected_ids)
    actual_set = set(result_ids)

    missing = expected_set - actual_set
    extra = actual_set - expected_set

    if missing or extra:
        raise RuntimeError(
            "Incomplete or mismatched evaluation. "
            f"Missing={len(missing)}, Extra={len(extra)}. "
            "Do not report partial output as a full-year result."
        )

    if len(rows) != len(targets):
        raise RuntimeError(
            "Result and target counts differ"
        )

    for row in rows:
        date = row["date"]

        if not (
            args.start <= date <= args.end
        ):
            raise RuntimeError(
                f"Out-of-range evaluated event: {date}"
            )

    unseen = [
        row for row in rows
        if int(row["train_exact_fact_count"]) == 0
    ]

    seen = [
        row for row in rows
        if int(row["train_exact_fact_count"]) > 0
    ]

    if len(rows) != len(unseen) + len(seen):
        raise AssertionError(
            "Seen/unseen partition is incomplete"
        )

    groups = {
        "ALL_2023": rows,
        "UNSEEN_TRAIN_FACT": unseen,
        "SEEN_TRAIN_FACT": seen,
    }

    print()
    print("=" * 84)
    print("KGTRANSFORMER FULL-YEAR SINGLE-EDGE MASKED PREDICTION")
    print("=" * 84)
    print("Test range:", args.start, "to", args.end)
    print("Unique targets:", len(rows))
    print("Unseen during training:", len(unseen))
    print("Seen during training:", len(seen))
    print("Entity candidates: 14,196")
    print("Relation candidates: 19")
    print("Masking: one target event ID")
    print("Memory order: predict then update")
    print("Metrics: raw ranking")
    print("Strict PIT certified: NO")

    all_results = {}

    for group_name, subset in groups.items():
        if not subset:
            print(
                "\n[EMPTY GROUP]",
                group_name,
            )
            all_results[group_name] = {
                "N": 0,
                "metrics": None,
            }
            continue

        result = metrics(subset)

        all_results[group_name] = {
            "N": len(subset),
            "metrics": result,
        }

        print()
        print("=" * 84)
        print(group_name, "| N =", len(subset))
        print("=" * 84)

        print_task(
            "EXPERIMENT A | SINGLE-EDGE TAIL",
            result["tail"],
            False,
        )

        print_task(
            "EXPERIMENT B | TAIL-CONDITIONED RELATION",
            result["relation"],
            True,
        )

        print_task(
            "NATIVE FINDKG RELATION HEAD (HEAD ONLY)",
            result["native_relation"],
            True,
        )

        print("\nRELATION BREAKDOWN")
        print(
            f"{'Rel':<6}"
            f"{'Support':>9}"
            f"{'Precision':>12}"
            f"{'Recall':>12}"
            f"{'F1':>12}"
        )

        for c in result["relation"]["PerClass"]:
            print(
                f"{c['relation_id']:<6}"
                f"{c['support']:>9}"
                f"{c['precision']:>12.4f}"
                f"{c['recall']:>12.4f}"
                f"{c['f1']:>12.4f}"
            )

    print()
    print("=" * 84)
    print("LEAKAGE AND MASKING AUDIT")
    print("=" * 84)

    print(
        "Mask target once:",
        sum(
            int(row["target_edges_removed"]) == 1
            for row in rows
        ),
        "/",
        len(rows),
    )

    print(
        "Other edges preserved:",
        sum(
            str(row["other_edges_preserved"]).lower()
            == "true"
            for row in rows
        ),
        "/",
        len(rows),
    )

    print(
        "Single-edge event days:",
        sum(
            int(row["masked_day_edges"]) == 0
            for row in rows
        ),
    )

    print(
        "Same-day exact duplicate cases:",
        sum(
            int(row["same_day_exact_fact_copies"]) > 0
            for row in rows
        ),
    )

    print(
        "Same-day reverse-pair cases:",
        sum(
            int(row["same_day_reverse_pairs"]) > 0
            for row in rows
        ),
    )

    print(
        "Historical exact fact cases:",
        sum(
            int(row["prior_exact_fact_count"]) > 0
            for row in rows
        ),
    )

    print()
    print(
        "[NOTE] Unseen = exact H/R/T absent from "
        "2018-2021 training events."
    )
    print(
        "[NOTE] Unseen does not guarantee semantic "
        "novelty or absence of indirect leakage."
    )
    print(
        "[NOTE] Same-day context is retrospective; "
        "not strict ex-ante PIT."
    )

    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    report_path = out.with_suffix(".json")
    summary_csv = out.with_name(
        out.name + "_summary.csv"
    )

    payload = {
        "test_start": args.start,
        "test_end": args.end,
        "total_targets": len(rows),
        "unseen_targets": len(unseen),
        "seen_targets": len(seen),
        "unseen_definition": (
            "No exact (head,relation,tail) event "
            "in 2018-2021 training data"
        ),
        "strict_pit_certified": False,
        "groups": all_results,
    }

    report_path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    output_rows = []

    for group_name, entry in all_results.items():
        if entry["metrics"] is None:
            continue

        m = entry["metrics"]

        for task in (
            "tail",
            "relation",
            "native_relation",
        ):
            v = m[task]

            output_rows.append({
                "group": group_name,
                "task": task,
                "N": entry["N"],
                "MRR": v["MRR"],
                "Hits@1": v["Hits@1"],
                "Hits@5": v["Hits@5"],
                "Hits@10": v["Hits@10"],
                "Accuracy": v.get("Accuracy", ""),
                "Macro-F1-19": v.get(
                    "Macro-F1-19", ""
                ),
                "Macro-F1-Observed": v.get(
                    "Macro-F1-Observed", ""
                ),
                "Weighted-F1": v.get(
                    "Weighted-F1", ""
                ),
            })

    with summary_csv.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(output_rows[0]),
        )
        writer.writeheader()
        writer.writerows(output_rows)

    print()
    print("[SAVED]", report_path)
    print("[SAVED]", summary_csv)
    print("[PASS] All targets accounted for")
    print("[DONE] Full-year report finished")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=["prepare", "report"],
    )

    parser.add_argument(
        "--start",
        default="2023-01-01",
    )

    parser.add_argument(
        "--end",
        default="2023-12-31",
    )

    parser.add_argument(
        "--targets",
        default=(
            "outputs/kgtransformer_strict_eval/"
            "all_2023_target_ids.csv"
        ),
    )

    parser.add_argument(
        "--results",
        default=(
            "outputs/kgtransformer_strict_eval/"
            "official_masked_full_2023.csv"
        ),
    )

    parser.add_argument(
        "--out",
        default=(
            "outputs/kgtransformer_strict_eval/"
            "full_2023_grouped_report"
        ),
    )

    args = parser.parse_args()

    if args.end < args.start:
        raise ValueError("Invalid date range")

    if args.mode == "prepare":
        prepare(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
