# Unified Temporal KG → KGTransformer → KGC

**This directory is the source-code-only research mainline** for building a unified financial temporal knowledge graph, learning with FinDKG's KGTransformer / dynamic memory updater, and evaluating masked link prediction. It is separate from the repository's earlier `external/FinDKG-FinRL-Train2020/` pipeline and from the FinRL-X trading application in `src/`.

## Code reading order

| Step | Source file | Responsibility |
| --- | --- | --- |
| 1 | `unified_event_memory/build_event_store.py` | Normalize source events and availability timestamps |
| 2 | `unified_event_memory/build_unified_v2.py` | Prepare intermediate unified events |
| 3 | `unified_event_memory/build_unified_kg_v3.py` | Construct unified relation triples and ID mappings |
| 4 | `unified_event_memory/daily_asof_generator.py` | Build the temporal SQLite event store |
| 5 | `unified_event_memory/kgtransformer_event_loader.py` | Read event days; construct DGL graphs |
| 6 | `references/FinDKG/DKG/model/gnn/kgt.py` | Relation-aware graph Transformer |
| 7 | `unified_event_memory/fintkg_compat/embedding.py` | Actual dynamic updater loaded by the mainline |
| 8 | `references/FinDKG/DKG/model/model.py` | Combiner, graph readout and edge decoder |
| 9 | `unified_event_memory/train_unified_kgt_edge.py` | Edge likelihood, TBPTT, 2018–2021 training, 2022 validation, checkpoint selection |
| 10 | `experiments/kgtransformer_strict_eval/official_masked_link_prediction.py` | Frozen-checkpoint 2023 masked-event ranking |
| 11 | `experiments/kgtransformer_strict_eval/full_2023_analysis.py` | Prepare 2023 target IDs, compute MRR / Hits@K and breakdowns |

Other `references/FinDKG/` files are retained for imports and original-model comparison, not necessarily separate launch scripts. Do not remove the package `__init__.py` files.

## Pipeline

```text
FINDKG / SEC event sources
  -> unified event records and ID vocabularies
  -> temporal SQLite events
  -> daily DGL graphs
  -> EmbeddingUpdater (KGTransformer + recurrent memory updates)
  -> Combiner + EdgeModel (edge likelihood and parameter training)
  -> best-validation checkpoint
  -> 2023 target-ID list
  -> single-event masked graph + frozen model + historical dynamic memory
  -> tail / relation ranks, MRR, Hits@K
```

The **training** flow computes edge loss using a graph before that day's memory update. This should not be confused with hiding all of that day's edges: the EdgeModel still receives the daily graph during training.

The **official 2023 evaluation** masks one `event_id` when computing the target's scores; other same-day events and previously observed identical triples may remain available. Prediction for a day's targets precedes the full-day memory update. These safeguards do **not** amount to full point-in-time or novel-fact certification.

## Entrypoint

Run inside the dedicated module with the environment and data present:

```bash
cd kgtransformer_kgc
python main.py check
```

Further stages are `build`, `train`, `prepare`, `predict`, and `report`. They are **not** guaranteed to run from a clean Git clone because the research inputs, temporal DB, and checkpoints are not included in version control. They can write outputs or run GPU training; check prerequisites before execution.

The entrypoint resolves its paths relative to this module, not the repository root. A data-ready lab-server copy may use symlinks to its original data and `outputs/` directories. Do not commit or overwrite those data locations inadvertently.

## What this directory is *not*

- Not the `external/FinDKG-FinRL-Train2020/` historical FinRL integration branch.
- Not the PPO / A2C / DDPG training pipeline.
- Not strict fact-level masking of all historical identical triples.
- Not a guarantee of zero memory leakage or verified point-in-time input availability.

See [the repository-wide directory guide](../docs/REPOSITORY_GUIDE.md).
