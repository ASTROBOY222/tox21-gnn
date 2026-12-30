import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import argparse
import yaml
import torch
import numpy as np
import shap
import matplotlib.pyplot as plt
from torch_geometric.nn import global_mean_pool  # 🔥 IMPORTANT!

# Import model & dataset
from tox21_gnn.data.tox21_dataset import Tox21DataModule
from tox21_gnn.models.multitask_gnn import MultiTaskTox21GNN


def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def explain_with_shap(config, ckpt_path, num_samples=40):
    device = torch.device(config["training"]["device"])

    # ----- DATA -----
    data_module = Tox21DataModule(
        root=config["data"]["root"],
        batch_size=1,
        num_workers=0,
        train_ratio=config["data"]["train_ratio"],
        val_ratio=config["data"]["val_ratio"]
    )
    _, _, test_loader = data_module.setup()

    # ----- MODEL -----
    model = MultiTaskTox21GNN(
        num_node_features=config["model"]["num_node_features"],
        num_tasks=config["model"]["num_tasks"],
        hidden_dim=config["model"]["hidden_dim"],
        dropout=config["model"]["dropout"],
        use_rdkit=True,
        rdkit_feat_dim=config["data"]["rdkit_feat_dim"],
    ).to(device)

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    # ----- COLLECT RDKit VECTORS (pooled per graph) -----
    rdkit_vectors = []
    for batch in test_loader:
        batch = batch.to(device)
        if hasattr(batch, "rdkit_feats"):
            rd_node = batch.rdkit_feats  # (nodes, 5)
            rd_pooled = global_mean_pool(rd_node, batch.batch)  # (1, 5)
            rdkit_vectors.append(rd_pooled.cpu().numpy())
        if len(rdkit_vectors) >= num_samples:
            break

    rdkit_vectors = np.vstack(rdkit_vectors)  # shape = (num_samples, 5)
    print(f"✔ Final RDKit vectors shape: {rdkit_vectors.shape}")

    # ----- SHAP PER TASK (FIXED FOR INDEX ERROR) -----
    num_tasks = model.fc.out_features  # typically 12 assays
    os.makedirs("results/shap_tasks", exist_ok=True)

    print(f"\n📊 Running SHAP for EACH task (total {num_tasks})...")

    for task in range(num_tasks):
        print(f"➡ Explaining toxicity task {task + 1}/{num_tasks}...")

        # Predict one output only — avoid broadcasting errors
        def predict_single_task(rdkit_batch):
            tensor_input = torch.tensor(rdkit_batch, dtype=torch.float32).to(device)
            with torch.no_grad():
                rd_proj = model.rdkit_proj(tensor_input)   # RDKit → hidden_dim
                zeros = torch.zeros_like(rd_proj)          # fake graph embeddings
                out = model.fc(torch.cat([zeros, rd_proj], dim=1))
                return out[:, task].cpu().numpy()          # only this task

        # SHAP explainer for individual assay
        explainer = shap.KernelExplainer(predict_single_task, rdkit_vectors[:5])
        shap_values_task = explainer.shap_values(rdkit_vectors[:20], nsamples=50)

        # Save plot
        plt.figure()
        shap.summary_plot(
            shap_values_task,
            rdkit_vectors[:20],
            show=False,
            feature_names=["MolWt", "TPSA", "Aromatic", "Donors", "Acceptors"]
        )
        save_path = f"results/shap_tasks/shap_task_{task}.png"
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"   📌 Saved: {save_path}")

    print("\n🎉 ALL TASK-WISE SHAP PLOTS SAVED IN: results/shap_tasks/")


# -----------------------------
# MAIN EXECUTION
# -----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    explain_with_shap(config, args.ckpt)
