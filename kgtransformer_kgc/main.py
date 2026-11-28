#!/usr/bin/env python3
"""Unified entrypoint for the real FinDKG -> Unified Dynamic KG -> KGT -> KGC mainline.

This orchestration file does not reimplement the research model or training objective.
It invokes the retained original project scripts in their correct stage order.
Run from this project's root; use the same Python/DGL/PyTorch environment as the server.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STAGES = [
    ("events_v1", ["unified_event_memory/build_event_store.py"], [
        "kg/data/findkg/findkg_full_edges_with_dates.csv",
        "kg/data/edges_v4_full.csv",
        "rag/data/features/sec_rag_events_2018_2026.csv",
    ]),
    ("events_v2", ["unified_event_memory/build_unified_v2.py"], [
        "outputs/unified_event_memory_v1/unified_events.csv",
        "kg/data/findkg/findkg_full_edges_with_dates.csv",
        "kg/data/findkg/portfolio_entity_map.csv",
        "references/FinDKG/FinDKG_dataset/FinDKG-full/entity2id.txt",
    ]),
    ("unified_kg_v3", ["unified_event_memory/build_unified_kg_v3.py"], [
        "outputs/unified_event_memory_v2/unified_edges.csv",
        "outputs/unified_event_memory_v2/sec_numeric_signals.csv",
        "references/FinDKG/FinDKG_dataset/FinDKG-full/entity2id.txt",
        "kg/data/findkg/portfolio_entity_map.csv",
    ]),
    ("temporal_db", ["unified_event_memory/daily_asof_generator.py", "build"], [
        "outputs/unified_temporal_kg_v3/unified_temporal_edges.csv",
        "outputs/unified_temporal_kg_v3/sec_signal_nodes.csv",
    ]),
    ("dgl_sample", ["unified_event_memory/kgtransformer_event_loader.py", "--sample-date", "2018-03-11", "--state-date", "2022-06-15", "--save-sample", "outputs/unified_kgtransformer_loader_v1/sample_20180311.bin"], [
        "outputs/unified_daily_asof_v1/temporal_kg.sqlite",
        "outputs/unified_temporal_kg_v3/entity2id.json",
        "outputs/unified_temporal_kg_v3/relation2id.json",
    ]),
]

def run(cmd):
    command = [sys.executable] + cmd
    print("RUN:", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)

def missing(paths):
    return [name for name in paths if not (ROOT / name).exists()]

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["check", "build", "train", "prepare", "predict", "report", "all"])
    ap.add_argument("--from-stage", choices=[x[0] for x in STAGES], default=STAGES[0][0])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--checkpoint", default="outputs/unified_kgt_edge_training_v2/best_validation.pt")
    ap.add_argument("--out", default="outputs/kgtransformer_strict_eval/official_masked_full_2023")
    args = ap.parse_args()
    target_csv="outputs/kgtransformer_strict_eval/all_2023_target_ids.csv"
    result_csv = args.out + ".csv"
    if args.stage == "check":
        for name, _, prerequisites in STAGES:
            absent=missing(prerequisites)
            print(f"{name}: {'READY' if not absent else 'MISSING'}")
            for p in absent: print("  -",p)
        print("checkpoint:", "READY" if not missing([args.checkpoint]) else "MISSING", args.checkpoint)
        return
    if args.stage in ("build", "all"):
        start=[s[0] for s in STAGES].index(args.from_stage)
        for name, cmd, prerequisites in STAGES[start:]:
            absent=missing(prerequisites)
            if absent:
                raise SystemExit(f"{name}: missing upstream inputs:\n"+"\n".join(absent)+"\nUse existing server outputs or restore input data.")
            run([cmd[0], *cmd[1:]])
    if args.stage in ("train", "all"):
        run(["unified_event_memory/train_unified_kgt_edge.py", "--epochs",str(args.epochs),"--out", "outputs/unified_kgt_edge_training_v2"])
    if args.stage in ("prepare", "all"):
        run(["experiments/kgtransformer_strict_eval/full_2023_analysis.py", "prepare", "--start", "2023-01-01", "--end", "2023-12-31", "--targets", target_csv])
    if args.stage in ("predict", "all"):
        absent=missing([args.checkpoint,target_csv])
        if absent: raise SystemExit("Missing required files: "+", ".join(absent))
        run(["experiments/kgtransformer_strict_eval/official_masked_link_prediction.py", "--checkpoint",args.checkpoint,"--targets-csv",target_csv,"--replay-start","2018-01-01","--test-start","2023-01-01","--test-end","2023-12-31","--seed","42","--device",args.device,"--log-every","50","--out",args.out])
    if args.stage in ("report", "all"):
        absent=missing([target_csv,result_csv])
        if absent: raise SystemExit("Missing required files: "+", ".join(absent))
        run(["experiments/kgtransformer_strict_eval/full_2023_analysis.py", "report", "--start","2023-01-01","--end","2023-12-31","--targets",target_csv,"--results",result_csv,"--out","outputs/kgtransformer_strict_eval/full_2023_grouped_report"])

if __name__ == "__main__": main()
