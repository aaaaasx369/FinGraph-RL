# Repository map

This repository contains the FinRL-X trading application and **several related but distinct research pipelines**. Paths are retained to avoid breaking Python imports, relative data paths, notebooks, and historical experiments.

## Start here

| Goal | Directory | Entry point |
| --- | --- | --- |
| FinRL-X application, backtesting, strategies, execution | [`src/`](../src/) | `src/main.py` |
| Unified temporal KG → KGTransformer → KGC (2023 masked link prediction) | [`kgtransformer_kgc/`](../kgtransformer_kgc/) | [`kgtransformer_kgc/main.py`](../kgtransformer_kgc/main.py) |
| Earlier FinDKG ↔ FinRL 2020 research | [`external/FinDKG-FinRL-Train2020/`](../external/FinDKG-FinRL-Train2020/) | `train_DKG_train2020.py` |
| SEC filing and RAG signal construction | [`rag/scripts/`](../rag/scripts/) | Individual data-processing scripts |
| FinRL + SEC-RAG experiments | [`sec_rag_drl/`](../sec_rag_drl/) | [`sec_rag_drl/README.md`](../sec_rag_drl/README.md) |
| Other experimental comparisons / robustness studies | [`experiments/`](../experiments/) | Individual experiment scripts |
| Historical FinDKG feature preparation | [`kg/scripts/`](../kg/scripts/) | Data preparation scripts |
| Four-way FinDKG / SEC experiments | [`scripts/`](../scripts/) | `run_fourway_train2020.py` |
| Demos and notebooks | [`examples/`](../examples/) | [`examples/README.md`](../examples/README.md) |
| Figures and project notes | [`figs/`](../figs/), [`docs/`](./) | This guide |

## The KGTransformer-to-KGC research mainline

```text
kgtransformer_kgc/
├── main.py
├── unified_event_memory/
│   ├── build_event_store.py
│   ├── build_unified_v2.py
│   ├── build_unified_kg_v3.py
│   ├── daily_asof_generator.py
│   ├── kgtransformer_event_loader.py
│   ├── fintkg_compat/embedding.py
│   └── train_unified_kgt_edge.py
├── references/FinDKG/
│   └── DKG/                     # retained original-model dependencies
└── experiments/kgtransformer_strict_eval/
    ├── official_masked_link_prediction.py
    └── full_2023_analysis.py
```

Follow [the KGTransformer-KGC module guide](../kgtransformer_kgc/README.md) to understand input data, training, masking, and evaluation.

**Important:** The two FinDKG trees are *not* interchangeable duplicates:

- `external/FinDKG-FinRL-Train2020/` belongs to a historical 2020-training / FinRL feature integration pipeline.
- `kgtransformer_kgc/references/FinDKG/` is retained alongside the newer Unified Temporal KG → KGC mainline; that mainline also loads `unified_event_memory/fintkg_compat/embedding.py`.

Do **not** delete, move, or deduplicate these modules by filename alone. Compare the call sites, code differences, and checkpoints before a future consolidation.

## Code and data boundaries

- The tracked `kgtransformer_kgc/` folder is a **source-code-only** snapshot.
- Training data, SQLite temporal databases, model checkpoints, local `outputs/`, and generated features must be supplied by the research environment; they are not reconstructed by a plain Git clone.
- `kgtransformer_kgc/main.py check` verifies prerequisite paths, **not** full import compatibility, CUDA readiness, reproducibility, or point-in-time certification.
- The official KGC evaluation masks **one target event ID**, preserving other same-day edges and historical repeated triples. It should not be described as strict previously-unseen-fact prediction.
- Do not commit API keys, `.env`, private datasets, checkpoints, or generated binary caches.

## Safe maintenance policy

1. Keep published/used scripts and paths intact unless call sites have been audited and a migration test passes.
2. Prefer a branch / pull request for structural changes.
3. Keep research datasets and checkpoints outside version control.
4. Remove tracked `__pycache__` / `*.pyc` artifacts (ignored already by [`.gitignore`](../.gitignore)).
5. Reconcile duplicated `.gitignore` rules and older experiment branches only in a separate, reviewed refactor.
