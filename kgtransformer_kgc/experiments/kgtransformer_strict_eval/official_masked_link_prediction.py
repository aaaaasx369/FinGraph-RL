#!/usr/bin/env python3
"""
Unified Dynamic KG + FinDKG KGTransformer
Official-style Single-Edge Masked Link Prediction

Experiment A:
    (head, relation, ?, T1) -> tail

Experiment B:
    (head, ?, tail, T1) -> relation

Procedure:
    1. Replay historical event days chronologically.
    2. On target day T1, remove exactly one target event.
    3. Preserve all other T1 events.
    4. Score using memory from strictly earlier days.
    5. Update memory with full original T1 batch AFTER scoring.

Uses existing frozen checkpoint.
Does not retrain or modify FinRL-X.

Important:
    - Native relation head is conditioned on head + graph,
      not on the known tail.
    - Tail-conditioned relation ranking is computed using
      the original trained relation and tail decoders.
    - This is retrospective same-day completion, not
      certified strict PIT forecasting.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import random
import sys
from collections import Counter
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))
sys.path.insert(
    0,
    str(ROOT / "references/FinDKG")
)

import torch
import dgl

from DKG import settings
from DKG.model import MultiAspectEmbedding
from DKG.model.model import Combiner, EdgeModel
from DKG.model.time_interval_transform import (
    TimeIntervalTransform,
)

from unified_event_memory.kgtransformer_event_loader import (
    UnifiedTemporalLoader,
)

COMPAT_FILE = (
    ROOT
    / "unified_event_memory"
    / "fintkg_compat"
    / "embedding.py"
)

spec = importlib.util.spec_from_file_location(
    "DKG.model.embedding_compat",
    str(COMPAT_FILE)
)

compat = importlib.util.module_from_spec(spec)

sys.modules[spec.name] = compat
spec.loader.exec_module(compat)

EmbeddingUpdater = compat.EmbeddingUpdater


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--checkpoint",
        default=(
            "outputs/unified_kgt_edge_training_v2/"
            "best_validation.pt"
        )
    )

    p.add_argument(
        "--targets-csv",
        default="",
        help="Reuse exact target IDs from an earlier CSV."
    )

    p.add_argument(
        "--samples",
        type=int,
        default=30
    )

    p.add_argument(
        "--seed",
        type=int,
        default=42
    )

    p.add_argument(
        "--replay-start",
        default="2018-01-01"
    )

    p.add_argument(
        "--test-start",
        default="2023-01-01"
    )

    p.add_argument(
        "--test-end",
        default="2023-12-31"
    )

    p.add_argument(
        "--device",
        default=(
            "cuda:0"
            if torch.cuda.is_available()
            else "cpu"
        )
    )

    p.add_argument(
        "--out",
        default=(
            "outputs/kgtransformer_strict_eval/"
            "official_masked_30"
        )
    )

    p.add_argument(
        "--log-every",
        type=int,
        default=50
    )

    return p.parse_args()


def resolve(path):
    p = Path(path).expanduser()
    return p if p.is_absolute() else ROOT / p


def triple(event):
    return (
        int(event["head_id"]),
        int(event["relation_id"]),
        int(event["tail_id"]),
    )


def file_hash(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def iter_event_days(loader, start, end):
    """
    Use the same SQLite connection as
    UnifiedTemporalLoader.

    Preserve actual event IDs so a single target
    can be removed without removing other edges.
    """
    sql = """
        SELECT event_id, available_at, payload
        FROM events
        WHERE substr(available_at,1,10) >= ?
          AND substr(available_at,1,10) <= ?
        ORDER BY available_at, event_id
    """

    cursor = loader.con.execute(
        sql,
        (start, end)
    )

    def read_events():
        for row in cursor:
            event = json.loads(row["payload"])

            event["_masked_eval_id"] = str(
                row["event_id"]
            )

            event["available_at"] = str(
                row["available_at"]
            )

            yield event

    for day, grouped in groupby(
        read_events(),
        key=lambda e: e["available_at"][:10]
    ):
        yield day, list(grouped)


def select_targets(loader, args):
    if args.targets_csv:
        path = resolve(args.targets_csv)

        if not path.exists():
            raise FileNotFoundError(path)

        with path.open(
            "r",
            encoding="utf-8",
            newline=""
        ) as f:
            rows = list(csv.DictReader(f))

        ids = [
            str(row["event_id"])
            for row in rows
        ]

        if not ids:
            raise RuntimeError(
                "Target CSV is empty"
            )

        if len(ids) != len(set(ids)):
            raise RuntimeError(
                "Duplicate target event IDs"
            )

        print(
            "[TARGETS] Reusing",
            len(ids),
            "existing event IDs",
            flush=True
        )

        return set(ids)

    if args.samples < 1:
        raise ValueError(
            "--samples must be >= 1"
        )

    rng = random.Random(args.seed)

    selected = []
    total = 0

    for day, events in iter_event_days(
        loader,
        args.test_start,
        args.test_end
    ):
        for event in events:
            eid = event["_masked_eval_id"]

            total += 1

            if len(selected) < args.samples:
                selected.append(eid)
            else:
                index = rng.randrange(total)

                if index < args.samples:
                    selected[index] = eid

    if not selected:
        raise RuntimeError(
            "No test events found"
        )

    print(
        "[TARGETS]",
        len(selected),
        "sampled from",
        total,
        "test events",
        flush=True
    )

    return set(selected)


def load_checkpoint(loader, checkpoint_path):
    ckpt = torch.load(
        str(checkpoint_path),
        map_location="cpu",
        weights_only=True
    )

    if ckpt.get("objective") != "original_findkg_edge_only":
        raise RuntimeError(
            "Unexpected checkpoint objective"
        )

    n = int(ckpt["entities"])
    r = int(ckpt["relations"])
    dim = int(ckpt["embedding_dim"])

    if (
        n != loader.num_nodes
        or r != loader.num_relations
        or dim != 200
    ):
        raise RuntimeError(
            "Checkpoint dimensions do not match KG"
        )

    vocab_dir = (
        ROOT
        / "outputs"
        / "unified_temporal_kg_v3"
    )

    for filename, expected in ckpt[
        "vocab_sha256"
    ].items():
        actual = file_hash(
            vocab_dir / filename
        )

        if actual != expected:
            raise RuntimeError(
                f"Vocabulary mismatch: {filename}"
            )

    print(
        "[PASS] Checkpoint + vocabulary",
        flush=True
    )

    return ckpt


def initialize_model(ckpt, device):
    n = int(ckpt["entities"])
    r = int(ckpt["relations"])
    dim = int(ckpt["embedding_dim"])

    combiner = Combiner(
        static_emb_dim=dim,
        dynamic_emb_dim=dim,
        static_dynamic_combine_mode="concat",
        graph_conv=None,
        num_rels=r,
        dropout=0.0,
        activation=None
    ).to(device)

    decoder = EdgeModel(
        num_entities=n,
        num_rels=r,
        rel_embed_dim=dim,
        combiner=combiner,
        dropout=0.0
    ).to(device)

    combiner.load_state_dict(
        ckpt["combiner"],
        strict=True
    )

    decoder.load_state_dict(
        ckpt["edge_model"],
        strict=True
    )

    if (
        decoder.transform_tail[0].in_features != 1000
        or decoder.transform_rel[0].in_features != 600
    ):
        raise RuntimeError(
            "Unexpected trained decoder dimensions"
        )

    # Same original FinDKG pairwise temporal state.
    clock = torch.zeros(
        n,
        n + 1,
        2,
        dtype=settings.INTER_EVENT_TIME_DTYPE,
        device=device
    )

    updater = EmbeddingUpdater(
        num_nodes=n,
        in_dim=dim,
        structural_hid_dim=dim,
        temporal_hid_dim=dim,
        node_latest_event_time=clock,
        num_rels=r,
        rel_embed_dim=dim,
        graph_structural_conv="KGT+RNN",
        graph_temporal_conv="KGT+RNN",
        num_gconv_layers=2,
        num_rnn_layers=1,
        num_node_types=1,
        num_heads=8,
        time_interval_transform=TimeIntervalTransform(
            log_transform=True
        ),
        dropout=0.0,
        activation=None,
        graph_name="FinDKG"
    ).to(device)

    updater.load_state_dict(
        ckpt["updater"],
        strict=True
    )

    static = MultiAspectEmbedding(
        structural=ckpt[
            "static_structural"
        ].to(device),
        temporal=ckpt[
            "static_temporal"
        ].to(device)
    )

    for model in (
        combiner,
        decoder,
        updater
    ):
        model.eval()
        model.requires_grad_(False)

    entity_memory = MultiAspectEmbedding(
        structural=torch.zeros(
            n, 1, dim
        ),
        temporal=torch.zeros(
            n, 1, dim, 2
        )
    )

    relation_memory = MultiAspectEmbedding(
        structural=torch.zeros(
            r, 1, dim, 2
        ),
        temporal=torch.zeros(
            r, 1, dim, 2
        )
    )

    return (
        combiner,
        decoder,
        updater,
        static,
        entity_memory,
        relation_memory
    )


def create_masked_graph(
    loader,
    day,
    events,
    target
):
    """
    Remove one event ID only.

    Other events and their relations are preserved.
    Do not insert the gold Tail as an artificial node.
    """

    target_id = target["_masked_eval_id"]

    remaining = [
        e for e in events
        if e["_masked_eval_id"] != target_id
    ]

    if len(remaining) != len(events) - 1:
        raise AssertionError(
            "Target masking removed an incorrect "
            "number of events"
        )

    expected = Counter(
        e["_masked_eval_id"]
        for e in events
        if e["_masked_eval_id"] != target_id
    )

    actual = Counter(
        e["_masked_eval_id"]
        for e in remaining
    )

    assert expected == actual
    assert target_id not in actual

    head, relation, tail = triple(target)

    if remaining:
        # Preserve the real Unified KG graph schema.
        graph = loader.graph_from_events(
            day,
            remaining
        )

        global_ids = graph.ndata[dgl.NID].long()

        head_present = bool(
            (global_ids == head).any().item()
        )

        if not head_present:
            # Add only the query Head.
            # Existing graph features receive a
            # correctly shaped zero row.
            data = {}

            for name, tensor in graph.ndata.items():
                shape = (1,) + tuple(
                    tensor.shape[1:]
                )

                data[name] = torch.zeros(
                    shape,
                    dtype=tensor.dtype,
                    device=tensor.device
                )

            data[dgl.NID] = torch.tensor(
                [head],
                dtype=global_ids.dtype,
                device=global_ids.device
            )

            graph.add_nodes(
                1,
                data=data
            )

    else:
        # Single-edge day:
        # there are no other current-day edges.
        # A single query Head is the only context node.
        empty = torch.empty(
            0,
            dtype=torch.int64
        )

        graph = dgl.graph(
            (empty, empty),
            num_nodes=1
        )

        graph.ndata[dgl.NID] = torch.tensor(
            [head],
            dtype=torch.int64
        )

        graph.ndata["node_type"] = torch.zeros(
            1,
            dtype=torch.int64
        )

        graph.edata["rel_type"] = torch.empty(
            0,
            dtype=torch.int64
        )

    graph.num_all_nodes = loader.num_nodes
    graph.num_relations = loader.num_relations

    ids = graph.ndata[dgl.NID].long()

    assert int(
        (ids == head).sum().item()
    ) == 1

    assert graph.num_edges() == len(remaining)

    # Verify the graph preserves all other
    # H/R/T edges, including duplicate triples.
    remaining_triples = Counter(
        triple(e) for e in remaining
    )

    src, dst = graph.edges()

    graph_triples = Counter()

    rels = graph.edata[
        "rel_type"
    ].long()

    for i in range(graph.num_edges()):
        graph_triples[(
            int(ids[src[i]].item()),
            int(rels[i].item()),
            int(ids[dst[i]].item())
        )] += 1

    assert graph_triples == remaining_triples

    duplicate_facts = sum(
        triple(e) == (
            head, relation, tail
        )
        for e in remaining
    )

    reverse_pairs = sum(
        int(e["head_id"]) == tail
        and int(e["tail_id"]) == head
        for e in remaining
    )

    audit = {
        "original_day_edges": len(events),
        "masked_day_edges": len(remaining),
        "target_edges_removed": 1,
        "other_edges_preserved": True,
        "same_day_exact_fact_copies":
            duplicate_facts,
        "same_day_reverse_pairs":
            reverse_pairs,
        "head_in_context": True,
        "tail_naturally_in_context": bool(
            (ids == tail).any().item()
        ),
    }

    return graph, audit


def get_rank(logits, gold):
    """
    Rank with deterministic candidate-ID tie break.
    """
    gold = int(gold)

    positions = torch.arange(
        logits.numel(),
        device=logits.device
    )

    gold_value = logits[gold]

    ahead = (
        (logits > gold_value)
        |
        (
            (logits == gold_value)
            & (positions < gold)
        )
    )

    return 1 + int(
        ahead.sum().item()
    )


@torch.no_grad()
def predict_target(
    graph,
    target,
    combiner,
    decoder,
    static,
    entity_memory,
    relation_memory,
    num_relations,
    device
):
    h, gold_r, gold_t = triple(target)

    graph = graph.to(device)

    global_ids = graph.ndata[
        dgl.NID
    ].long()

    static_batch = static.structural[
        global_ids
    ]

    dynamic_batch = entity_memory.structural[
        global_ids.cpu()
    ][:, -1, :].to(device)

    # Official trained Combiner.
    combined = combiner(
        static_batch,
        dynamic_batch,
        graph
    )

    head_pos = torch.nonzero(
        global_ids == h,
        as_tuple=False
    ).flatten()

    assert head_pos.numel() == 1

    head_emb = combined[
        head_pos
    ]

    # Official trained GraphReadout.
    graph_emb = decoder.graph_emb(
        graph,
        combined,
        static_batch,
        dynamic_batch
    )

    if head_emb.shape[1] != 400:
        raise RuntimeError(
            "Unexpected combined entity dimension"
        )

    if graph_emb.shape[1] != 200:
        raise RuntimeError(
            "Unexpected graph embedding dimension"
        )

    # ---------------------------------------------
    # Official native Relation Head
    # p(r | h, graph)
    # ---------------------------------------------
    native_relation_logits = (
        decoder.transform_rel(
            torch.cat(
                (
                    head_emb,
                    graph_emb
                ),
                dim=1
            )
        ).squeeze(0)
    )

    # ---------------------------------------------
    # Original trained Tail Decoder
    # p(t | h, r, graph)
    # ---------------------------------------------
    relation_ids = torch.arange(
        num_relations,
        device=device
    )

    static_relation = decoder.rel_embeds[
        relation_ids
    ]

    dynamic_relation = relation_memory.structural[
        :, -1, :, 1
    ].to(device)

    relation_vectors = torch.cat(
        (
            static_relation,
            dynamic_relation
        ),
        dim=1
    )

    tail_inputs = torch.cat(
        (
            head_emb.expand(
                num_relations, -1
            ),
            graph_emb.expand(
                num_relations, -1
            ),
            relation_vectors
        ),
        dim=1
    )

    all_tail_logits = decoder.transform_tail(
        tail_inputs
    )

    # Experiment A:
    # Known H,R -> predict T.
    tail_logits = all_tail_logits[
        gold_r
    ]

    # Experiment B:
    # Known H,T -> predict R.
    #
    # The native Relation Head does not use T.
    # Combine two original trained decoders:
    #
    # log P(r|h,G) + log P(t|h,r,G)
    conditional_relation_logits = (
        torch.log_softmax(
            native_relation_logits,
            dim=0
        )
        +
        torch.log_softmax(
            all_tail_logits,
            dim=1
        )[:, gold_t]
    )

    for tensor in (
        tail_logits,
        native_relation_logits,
        conditional_relation_logits
    ):
        if not torch.isfinite(
            tensor
        ).all().item():
            raise RuntimeError(
                "Nonfinite model prediction"
            )

    return {
        "tail_rank": get_rank(
            tail_logits,
            gold_t
        ),
        "tail_pred_id": int(
            tail_logits.argmax().item()
        ),
        "relation_rank": get_rank(
            conditional_relation_logits,
            gold_r
        ),
        "relation_pred_id": int(
            conditional_relation_logits.argmax().item()
        ),
        "native_relation_rank": get_rank(
            native_relation_logits,
            gold_r
        ),
        "native_relation_pred_id": int(
            native_relation_logits.argmax().item()
        ),
        "tail_gold_logprob": float(
            torch.log_softmax(
                tail_logits,
                dim=0
            )[gold_t].item()
        ),
        "relation_gold_logprob": float(
            torch.log_softmax(
                conditional_relation_logits,
                dim=0
            )[gold_r].item()
        ),
    }


def ranking_metrics(rows, field):
    ranks = [
        int(row[field])
        for row in rows
    ]

    n = len(ranks)

    return {
        "N": n,
        "MRR": sum(
            1.0 / r for r in ranks
        ) / n,
        "Hits@1": sum(
            r <= 1 for r in ranks
        ) / n,
        "Hits@5": sum(
            r <= 5 for r in ranks
        ) / n,
        "Hits@10": sum(
            r <= 10 for r in ranks
        ) / n,
    }


def classification_metrics(
    rows,
    prediction_field,
    num_classes
):
    matrix = [
        [0] * num_classes
        for _ in range(num_classes)
    ]

    for row in rows:
        true_r = int(
            row["relation_id"]
        )

        pred_r = int(
            row[prediction_field]
        )

        matrix[true_r][pred_r] += 1

    per_class = []

    for r in range(num_classes):
        tp = matrix[r][r]
        support = sum(matrix[r])

        predicted = sum(
            matrix[j][r]
            for j in range(num_classes)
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
            if precision + recall
            else 0.0
        )

        per_class.append({
            "relation_id": r,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "predicted": predicted,
        })

    n = len(rows)

    correct = sum(
        matrix[r][r]
        for r in range(num_classes)
    )

    observed = [
        item for item in per_class
        if item["support"] > 0
    ]

    return {
        "Accuracy": correct / n,
        "Correct": correct,
        "Macro-F1-19": sum(
            item["f1"]
            for item in per_class
        ) / num_classes,
        "Macro-F1-Observed": (
            sum(
                item["f1"]
                for item in observed
            ) / len(observed)
            if observed else 0.0
        ),
        "Weighted-F1": sum(
            item["f1"] * item["support"]
            for item in per_class
        ) / n,
        "PerClass": per_class,
        "ConfusionMatrix": matrix,
    }


def print_ranking(title, values):
    print()
    print(title)
    print("-" * 68)

    print("N       :", values["N"])
    print("MRR     :", f'{values["MRR"]:.6f}')
    print("Hits@1  :", f'{values["Hits@1"]:.4%}')
    print("Hits@5  :", f'{values["Hits@5"]:.4%}')
    print("Hits@10 :", f'{values["Hits@10"]:.4%}')


def main():
    args = parse_args()

    if args.test_end < args.test_start:
        raise ValueError(
            "Invalid test date range"
        )

    if args.test_start < args.replay_start:
        raise ValueError(
            "Test start precedes replay start"
        )

    device = torch.device(
        args.device
    )

    if (
        device.type == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError(
            "CUDA is not available"
        )

    torch.manual_seed(
        args.seed
    )

    loader = UnifiedTemporalLoader()

    try:
        chosen_ids = select_targets(
            loader,
            args
        )

        checkpoint_path = resolve(
            args.checkpoint
        )

        ckpt = load_checkpoint(
            loader,
            checkpoint_path
        )

        (
            combiner,
            decoder,
            updater,
            static,
            entity_memory,
            relation_memory
        ) = initialize_model(
            ckpt,
            device
        )

        rows = []

        completed = set()
        replay_days = 0
        replay_edges = 0

        train_triples = Counter()
        historical_triples = Counter()

        print()
        print("=" * 78)
        print("FINDKG KGTRANSFORMER SINGLE-EDGE MASKED LINK PREDICTION")
        print("=" * 78)
        print("Checkpoint:", checkpoint_path)
        print("Epoch:", ckpt["epoch"])
        print("Entities:", loader.num_nodes)
        print("Relations:", loader.num_relations)
        print("Selected targets:", len(chosen_ids))
        print("Mask: exactly one event ID")
        print("Other T1 edges preserved: YES")
        print("Prediction before T1 memory update: YES")
        print("Model retraining: NO")
        print("Strict PIT certified: NO")
        print("=" * 78)

        with torch.no_grad():
            for day, events in iter_event_days(
                loader,
                args.replay_start,
                args.test_end
            ):
                today_targets = [
                    e for e in events
                    if e["_masked_eval_id"] in chosen_ids
                ]

                for target in today_targets:
                    eid = target["_masked_eval_id"]

                    if eid in completed:
                        raise RuntimeError(
                            "Duplicate evaluated target"
                        )

                    graph, audit = create_masked_graph(
                        loader,
                        day,
                        events,
                        target
                    )

                    prediction = predict_target(
                        graph,
                        target,
                        combiner,
                        decoder,
                        static,
                        entity_memory,
                        relation_memory,
                        loader.num_relations,
                        device
                    )

                    h, r, t = triple(
                        target
                    )

                    row = {
                        "event_id": eid,
                        "date": day,
                        "head_id": h,
                        "relation_id": r,
                        "tail_id": t,
                        "train_exact_fact_count":
                            train_triples[(h, r, t)],
                        "prior_exact_fact_count":
                            historical_triples[(h, r, t)],
                        "historical_replay_days":
                            replay_days,
                        "historical_replay_edges":
                            replay_edges,
                        **audit,
                        **prediction,
                    }

                    rows.append(row)
                    completed.add(eid)

                    print(
                        "[TARGET]",
                        len(rows),
                        "/",
                        len(chosen_ids),
                        "date=", day,
                        "event=", eid,
                        "TailRank=", row["tail_rank"],
                        "RelationRank=", row["relation_rank"],
                        "NativeRelRank=",
                            row["native_relation_rank"],
                        "OtherEdges=",
                            row["masked_day_edges"],
                        flush=True
                    )

                # This is the original training order:
                # Predict first, update memory afterwards.
                full_graph = loader.graph_from_events(
                    day,
                    events
                )

                entity_memory, relation_memory = (
                    updater.forward(
                        prior_G=full_graph,
                        batch_G=full_graph,
                        cumul_G=full_graph,
                        static_entity_emb=static,
                        dynamic_entity_emb=entity_memory,
                        dynamic_relation_emb=relation_memory,
                        device=device
                    )
                )

                replay_days += 1
                replay_edges += len(events)

                for event in events:
                    key = triple(event)

                    historical_triples[key] += 1

                    if (
                        "2018-01-01"
                        <= day
                        <= "2021-12-31"
                    ):
                        train_triples[key] += 1

                if (
                    args.log_every > 0
                    and replay_days % args.log_every == 0
                ):
                    print(
                        "[REPLAY]",
                        "days=", replay_days,
                        "edges=", replay_edges,
                        "date=", day,
                        flush=True
                    )

                if completed == chosen_ids:
                    break

        missing = chosen_ids - completed

        if missing:
            raise RuntimeError(
                "Target IDs not found during replay: "
                + str(sorted(missing)[:10])
            )

        if not rows:
            raise RuntimeError(
                "No model predictions produced"
            )

        tail_metrics = ranking_metrics(
            rows,
            "tail_rank"
        )

        relation_metrics = ranking_metrics(
            rows,
            "relation_rank"
        )

        native_metrics = ranking_metrics(
            rows,
            "native_relation_rank"
        )

        relation_classification = (
            classification_metrics(
                rows,
                "relation_pred_id",
                loader.num_relations
            )
        )

        native_classification = (
            classification_metrics(
                rows,
                "native_relation_pred_id",
                loader.num_relations
            )
        )

        print()
        print("=" * 78)
        print("FINAL KGTRANSFORMER SINGLE-EDGE MASKED RESULTS")
        print("=" * 78)

        print_ranking(
            "EXPERIMENT A | TAIL PREDICTION (H,R -> T)",
            tail_metrics
        )

        print_ranking(
            "EXPERIMENT B | RELATION PREDICTION (H,T -> R)",
            relation_metrics
        )

        print(
            "Accuracy  :",
            f'{relation_classification["Accuracy"]:.4%}'
        )

        print(
            "Macro-F1 (19 classes):",
            f'{relation_classification["Macro-F1-19"]:.6f}'
        )

        print(
            "Macro-F1 (observed):",
            f'{relation_classification["Macro-F1-Observed"]:.6f}'
        )

        print_ranking(
            "FINRDKG NATIVE RELATION HEAD (H ONLY)",
            native_metrics
        )

        print(
            "Native Accuracy:",
            f'{native_classification["Accuracy"]:.4%}'
        )

        print(
            "Native Macro-F1 (19):",
            f'{native_classification["Macro-F1-19"]:.6f}'
        )

        print()
        print("MASKING AUDIT")
        print("-" * 68)

        print(
            "Target edges removed:",
            sum(
                row["target_edges_removed"]
                for row in rows
            ),
        )

        print(
            "All other edges preserved:",
            all(
                row["other_edges_preserved"]
                for row in rows
            ),
        )

        print(
            "Single-edge days:",
            sum(
                row["masked_day_edges"] == 0
                for row in rows
            ),
        )

        print(
            "Same-day identical fact cases:",
            sum(
                row["same_day_exact_fact_copies"] > 0
                for row in rows
            ),
        )

        print(
            "Same-day reverse-pair cases:",
            sum(
                row["same_day_reverse_pairs"] > 0
                for row in rows
            ),
        )

        print(
            "Facts seen during training:",
            sum(
                row["train_exact_fact_count"] > 0
                for row in rows
            ),
        )

        print(
            "Predict before day update: YES"
        )

        print(
            "Strict PIT certified: NO"
        )

        out = resolve(
            args.out
        )

        out.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        csv_path = out.with_suffix(
            ".csv"
        )

        json_path = out.with_suffix(
            ".json"
        )

        with csv_path.open(
            "w",
            encoding="utf-8",
            newline=""
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(rows[0])
            )

            writer.writeheader()
            writer.writerows(rows)

        report = {
            "name": (
                "FinDKG Unified Dynamic KG "
                "Single-Edge Masked Link Prediction"
            ),
            "checkpoint": str(
                checkpoint_path
            ),
            "checkpoint_epoch": int(
                ckpt["epoch"]
            ),
            "target_count": len(rows),
            "entity_candidates":
                loader.num_nodes,
            "relation_candidates":
                loader.num_relations,
            "mask": "single event ID",
            "memory_update_order":
                "predict_then_update",
            "same_day_other_edges_visible":
                True,
            "strict_pit_certified":
                False,
            "metrics_type": "raw_ranking",
            "experiment_A_tail":
                tail_metrics,
            "experiment_B_tail_conditioned_relation": {
                **relation_metrics,
                **relation_classification,
            },
            "native_relation_head": {
                **native_metrics,
                **native_classification,
            },
            "notes": [
                "Single target edge excluded from graph.",
                "All other same-day edges preserved.",
                "No synthetic gold tail node insertion.",
                "Dynamic memory updated after scoring.",
                "Native relation decoder is head-conditioned.",
                "Tail-conditioned relation ranking is composed from existing trained decoders.",
                "Same-day completion is not certified ex-ante PIT forecasting.",
                "Exact fact overlap and reverse pairs require interpretation.",
                "All rankings are raw, not filtered.",
            ],
            "rows": rows,
        }

        json_path.write_text(
            json.dumps(
                report,
                indent=2,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        print()
        print("[SAVED]", csv_path)
        print("[SAVED]", json_path)
        print("[DONE] Masked link prediction completed")

    finally:
        loader.close()


if __name__ == "__main__":
    main()
