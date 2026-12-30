import os
import sys
import argparse
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

# Allow importing from src/
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from tox21_gnn.data.tox21_dataset import Tox21DataModule
from tox21_gnn.models.multitask_gnn import MultiTaskTox21GNN

ASSAY_NAMES = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase",
    "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
    "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"
]


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


@torch.no_grad()
def eval_on_test(config, checkpoint_path, results_dir="results"):
    os.makedirs(results_dir, exist_ok=True)
    device = torch.device(config["training"]["device"])

    print("📥 Loading data...")
    dm = Tox21DataModule(
        root=config["data"]["root"],
        batch_size=1,  # 1 graph per batch → clean ROC
        num_workers=config["data"]["num_workers"],
        train_ratio=config["data"]["train_ratio"],
        val_ratio=config["data"]["val_ratio"],
        seed=42,
    )
    _, _, test_loader = dm.setup()

    print("🧠 Loading model...")
    model = MultiTaskTox21GNN(
        num_node_features=config["model"]["num_node_features"],
        num_tasks=config["model"]["num_tasks"],
        hidden_dim=config["model"]["hidden_dim"],
        dropout=config["model"]["dropout"],
    ).to(device)

    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    all_preds = []
    all_labels = []

    print("🔎 Running inference on TEST set...")
    for batch in test_loader:
        batch = batch.to(device)
        logits = model(batch)
        probs = torch.sigmoid(logits)

        all_preds.append(probs.cpu().numpy())

        y = batch.y
        if y.dim() == 1:
            y = y.unsqueeze(0)
        all_labels.append(y.cpu().numpy())

    preds = np.vstack(all_preds)   # [N, 12]
    labels = np.vstack(all_labels) # [N, 12]

    # =========================
    #  PER-TASK AUC CALCULATION
    # =========================
    per_task_aucs = []
    print("\n===== PER TASK AUC (TEST SET) =====")
    for i in range(preds.shape[1]):
        mask = ~np.isnan(labels[:, i])
        if mask.sum() < 10:
            per_task_aucs.append(np.nan)
            print(f"{ASSAY_NAMES[i]:<12}: insufficient valid labels, skipping")
            continue

        auc = roc_auc_score(labels[mask, i], preds[mask, i])
        per_task_aucs.append(auc)
        print(f"{ASSAY_NAMES[i]:<12}: {auc:.4f}")

    mean_auc = float(np.nanmean(per_task_aucs))
    print(f"\n📌 Mean TEST AUC (12 assays): {mean_auc:.4f}")

    # Save AUC table
    df_auc = pd.DataFrame({
        "assay": ASSAY_NAMES,
        "auc": per_task_aucs,
    })
    auc_csv_path = os.path.join(results_dir, "per_task_auc.csv")
    df_auc.to_csv(auc_csv_path, index=False)
    print(f"📄 Saved AUC table → {auc_csv_path}")

    # =========================
    #  ROC CURVE PLOT
    # =========================
    plt.figure(figsize=(10, 8))
    for i in range(preds.shape[1]):
        mask = ~np.isnan(labels[:, i])
        if mask.sum() < 10:
            continue
        try:
            fpr, tpr, _ = roc_curve(labels[mask, i], preds[mask, i])
            auc = roc_auc_score(labels[mask, i], preds[mask, i])
            plt.plot(fpr, tpr, label=f"{ASSAY_NAMES[i]} (AUC={auc:.3f})")
        except Exception:
            continue

    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Tox21 – ROC Curves per Assay (Test Set)")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    roc_path = os.path.join(results_dir, "roc_curves.png")
    plt.savefig(roc_path, dpi=300)
    plt.close()
    print(f"📊 ROC curves saved → {roc_path}")

    # =========================
    #  BAR PLOT OF AUCs
    # =========================
    plt.figure(figsize=(10, 5))
    x = np.arange(len(ASSAY_NAMES))
    y = per_task_aucs
    plt.bar(x, y)
    plt.xticks(x, ASSAY_NAMES, rotation=45, ha="right")
    plt.ylim(0.0, 1.0)
    plt.ylabel("ROC-AUC")
    plt.title(f"Tox21 – Per-Assay AUC (Test Set), mean={mean_auc:.3f}")
    for xi, yi in zip(x, y):
        if not np.isnan(yi):
            plt.text(xi, yi + 0.01, f"{yi:.2f}", ha="center", fontsize=7)
    plt.tight_layout()
    bar_path = os.path.join(results_dir, "auc_barplot.png")
    plt.savefig(bar_path, dpi=300)
    plt.close()
    print(f"📈 AUC bar plot saved → {bar_path}")

    # Save raw predictions/labels for further analysis
    npz_path = os.path.join(results_dir, "test_preds_labels.npz")
    np.savez(npz_path, preds=preds, labels=labels)
    print(f"💾 Saved raw predictions+labels → {npz_path}")

    return mean_auc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    mean_auc = eval_on_test(config, args.ckpt)
    print(f"\n🎯 DONE — Mean TEST AUC: {mean_auc:.4f}")


if __name__ == "__main__":
    main()
