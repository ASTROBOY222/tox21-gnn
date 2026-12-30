import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

# Add src/ to path
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from tox21_gnn.data.tox21_dataset import Tox21DataModule
from tox21_gnn.models.multitask_gnn import MultiTaskTox21GNN

ASSAY_NAMES = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase",
    "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
    "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"
]

# ============================
# 📌 STEP 9 — RELATION GRAPH VISUALIZATION (Publication Ready)
# ============================
def visualize_tox21_relation_graph(config, ckpt_path, num_samples=30, conf_threshold=0.5):
    """
    📌 Create a high-quality relation graph between compounds & assays
    with edge confidence scoring based on GNN predictions (for research papers).
    """
    import matplotlib.pyplot as plt
    import networkx as nx

    device = torch.device(config["training"]["device"])
    os.makedirs("results", exist_ok=True)

    # -------- Load Data --------
    print("\n📥 Loading data...")
    dm = Tox21DataModule(
        root=config["data"]["root"],
        batch_size=1,     # evaluate 1 molecule at a time
        num_workers=0,
        train_ratio=config["data"]["train_ratio"],
        val_ratio=config["data"]["val_ratio"],
        seed=42,
    )
    _, _, test_loader = dm.setup()

    # -------- Load Model --------
    print("🧠 Loading model...")
    model = MultiTaskTox21GNN(
        num_node_features=config["model"]["num_node_features"],
        num_tasks=config["model"]["num_tasks"],
        hidden_dim=config["model"]["hidden_dim"],
        dropout=config["model"]["dropout"],
    ).to(device)

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    # ---------- Build Graph ----------
    print(f"\n🔍 Using {num_samples} test compounds for visualization...")
    G = nx.Graph()

    # Add assay nodes first
    for assay in ASSAY_NAMES:
        G.add_node(assay, type="assay", label=assay)

    high_conf_count = 0
    sample_count = 0

    for batch in test_loader:
        if sample_count >= num_samples:
            break

        batch = batch.to(device)
        with torch.no_grad():
            logits = model(batch)
            probs = torch.sigmoid(logits).cpu().numpy()[0]

        mol_name = getattr(batch, "smiles", ["MOL_" + str(sample_count)])[0]
        smiles_short = mol_name[:14] + "..." if len(mol_name) > 14 else mol_name

        G.add_node(mol_name, type="compound", label=smiles_short)

        # Add edges based on confidence threshold
        for i, p in enumerate(probs):
            if p >= conf_threshold:
                G.add_edge(mol_name, ASSAY_NAMES[i], weight=float(p))
                high_conf_count += 1

        sample_count += 1

    print(f"✔ Added {high_conf_count} high-confidence edges (threshold={conf_threshold})")

    # ---------- Graph Visualization ----------
    plt.figure(figsize=(16, 12))
    pos = nx.spring_layout(G, k=1.5, iterations=80, seed=42)

    # Compound nodes (blue)
    comp_nodes = [n for n in G.nodes() if G.nodes[n]["type"] == "compound"]
    nx.draw_networkx_nodes(G, pos, nodelist=comp_nodes,
                           node_size=350, node_color="skyblue",
                           edgecolors="black", linewidths=1)

    # Assay nodes (red)
    assay_nodes = [n for n in G.nodes() if G.nodes[n]["type"] == "assay"]
    nx.draw_networkx_nodes(G, pos, nodelist=assay_nodes,
                           node_size=600, node_color="salmon",
                           edgecolors="black", linewidths=1.5)

    # Edges — weighted by confidence
    edges = G.edges()
    weights = [G[u][v]["weight"] * 3 for u, v in edges]
    colors = [G[u][v]["weight"] for u, v in edges]
    nx.draw_networkx_edges(G, pos, edgelist=edges,
                           width=weights, edge_color=colors,
                           edge_cmap=plt.cm.coolwarm, alpha=0.75)

    # Labels
    nx.draw_networkx_labels(G, pos,
                            labels={n: G.nodes[n]["label"] for n in G.nodes()},
                            font_size=8, font_weight="bold")

    # Title and legend
    plt.title("Compound–Assay Relation Graph (High-Confidence GNN Predictions)",
              fontsize=16, fontweight="bold", pad=20)
    legend = [
        plt.Line2D([0], [0], marker='o', color='w', label='Compounds',
                   markerfacecolor='skyblue', markersize=12),
        plt.Line2D([0], [0], marker='o', color='w', label='Assays',
                   markerfacecolor='salmon', markersize=12),
    ]
    plt.legend(handles=legend, loc="upper left")

    plt.axis("off")
    plt.tight_layout()
    save_path = "results/relation_graph_high_quality.png"
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"\n📌 Saved high-quality graph → {save_path}")
    return G


# ----------- MAIN SCRIPT -------------
if __name__ == "__main__":
    import yaml
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    G = visualize_tox21_relation_graph(config, args.ckpt, num_samples=50, conf_threshold=0.2)

    print("\n=== GRAPH SUMMARY ===")
    print(f"🧬 Total Nodes: {G.number_of_nodes()}")
    print(f"🔗 Total Edges: {G.number_of_edges()}")
