# Graph Report - tox21-gnn  (2026-12-30)

## Corpus Check
- 41 files · ~14,049 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 286 nodes · 498 edges · 23 communities (6 shown, 17 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 23 edges (avg confidence: 0.91)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- torch
- os
- TransformerConv
- Tox21DatasetLoader
- TransformerConv/transformer_gnn.py
- MultiTaskTox21GNN
- DataAnalyzer
- generate_final_report.py
- config.py
- TransformerConv
- train_transformer_gnn.py
- MultiTaskTransformerGNN
- Deepchem_Tox21.py

## God Nodes (most connected - your core abstractions)
1. `TransformerConv` - 12 edges
2. `DataAnalyzer` - 11 edges
3. `Tox21DatasetLoader` - 11 edges
4. `main()` - 10 edges
5. `MultiTaskTox21GNN` - 10 edges
6. `MultiTaskTransformerGNN` - 9 edges
7. `TransformerConv` - 9 edges
8. `main()` - 9 edges
9. `train()` - 8 edges
10. `Tox21DataModule` - 8 edges

## Surprising Connections (you probably didn't know these)
- `eval_on_test()` --uses--> `Tox21DataModule`  [INFERRED]
  scripts/eval_tox21.py → src/tox21_gnn/data/tox21_dataset.py
- `eval_on_test()` --uses--> `MultiTaskTox21GNN`  [INFERRED]
  scripts/eval_tox21.py → src/tox21_gnn/models/multitask_gnn.py
- `main()` --uses--> `Tox21DataModule`  [INFERRED]
  scripts/train_tox21.py → src/tox21_gnn/data/tox21_dataset.py
- `main()` --uses--> `MultiTaskTox21GNN`  [INFERRED]
  scripts/train_tox21.py → src/tox21_gnn/models/multitask_gnn.py
- `main()` --uses--> `Tox21DataModule`  [INFERRED]
  scripts/train_transformer_tox21.py → src/tox21_gnn/data/tox21_dataset.py

## Import Cycles
- None detected.

## Communities (23 total, 17 thin omitted)

### Community 0 - "torch"
Cohesion: 0.10
Nodes (11): atom_features(), bond_features(), smiles_to_graph(), get_rdkit_feats(), generate_scaffold(), scaffold_split(), atom_features(), bond_features() (+3 more)

### Community 1 - "os"
Cohesion: 0.11
Nodes (10): eval_on_test(), load_config(), main(), load_config(), main(), load_config(), main(), compute_tox21_metrics() (+2 more)

### Community 2 - "TransformerConv"
Cohesion: 0.08
Nodes (4): MultiTaskTransformerGNN, TransformerGNNWithAuxTasks, MultiHeadTransformerConv, TransformerConv

### Community 5 - "MultiTaskTox21GNN"
Cohesion: 0.13
Nodes (6): visualize_tox21_relation_graph(), explain_with_shap(), _rdkit_graph_features(), Tox21DataModule, Tox21Dataset, MultiTaskTox21GNN

### Community 8 - "config.py"
Cohesion: 0.17
Nodes (9): asdict(), DataConfig, _dict_to_dataclass(), ExperimentConfig, load_config(), LoggingConfig, ModelConfig, TrainingConfig (+1 more)

### Community 10 - "train_transformer_gnn.py"
Cohesion: 0.19
Nodes (7): evaluate(), masked_bce_loss(), _prepare_targets(), _safe_min_max(), _sanitize_graph_inplace(), scan_and_filter_graphs(), train()

## Knowledge Gaps
- **17 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Tox21DatasetLoader` connect `Tox21DatasetLoader` to `torch`?**
  _High betweenness centrality (0.128) - this node is a cross-community bridge._
- **Should `torch` be split into smaller, more focused modules?**
  _Cohesion score 0.09743589743589744 - nodes in this community are weakly interconnected._
- **Why does `DataAnalyzer` connect `DataAnalyzer` to `torch`?**
  _High betweenness centrality (0.117) - this node is a cross-community bridge._
- **Should `os` be split into smaller, more focused modules?**
  _Cohesion score 0.10526315789473684 - nodes in this community are weakly interconnected._
- **Why does `TransformerConv` connect `TransformerConv` to `TransformerConv/transformer_gnn.py`?**
  _High betweenness centrality (0.085) - this node is a cross-community bridge._
- **Should `TransformerConv` be split into smaller, more focused modules?**
  _Cohesion score 0.07956989247311828 - nodes in this community are weakly interconnected._
- **Should `Tox21DatasetLoader` be split into smaller, more focused modules?**
  _Cohesion score 0.11666666666666667 - nodes in this community are weakly interconnected._