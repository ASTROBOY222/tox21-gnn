import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
import argparse
import yaml
import torch

# Imports
from tox21_gnn.data.tox21_dataset import Tox21DataModule
from tox21_gnn.models.multitask_gnn import MultiTaskTox21GNN
from tox21_gnn.training.trainer import Trainer
from tox21_gnn.utils.seed import seed_everything


def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main(config_path):
    config = load_config(config_path)
    print(f"Loaded config for experiment: {config['experiment_name']}")

    # Set seed
    seed_everything(42)

    # -------------------- DATA -------------------- #
    print("Initializing Data Module...")
    data_module = Tox21DataModule(
        root=config["data"]["root"],
        batch_size=config["data"]["batch_size"],
        num_workers=config["data"]["num_workers"],
        train_ratio=config["data"]["train_ratio"],
        val_ratio=config["data"]["val_ratio"],
        seed=42
    )
    train_loader, val_loader, test_loader = data_module.setup()

    # 🔍 === DEBUG: Check one batch before training ===
    sample = next(iter(train_loader))
    print("\n=== DEBUG BATCH ===")
    print("Node feature shape:", sample.x.shape)
    print("Edge index shape:", sample.edge_index.shape)
    print("Labels shape:", sample.y.shape)
    print("Any NaNs in labels?:", torch.isnan(sample.y).any())
    print("Sample label values:", sample.y[:5])  # Show first 5 molecules

    # 🔍 Check RDKit features
    if hasattr(sample, "rdkit_feats"):
        print("🔥 RDKit found → shape:", sample.rdkit_feats.shape)
    else:
        print("❌ RDKit features MISSING in batch!")
    print("====================\n")
    # ================================================

    # -------------------- MODEL -------------------- #
    print("Initializing Model...")
    model = MultiTaskTox21GNN(
        num_node_features=config["model"]["num_node_features"],
        num_tasks=config["model"]["num_tasks"],
        hidden_dim=config["model"]["hidden_dim"],
        dropout=config["model"]["dropout"],
        rdkit_feat_dim=5     # 🚨 MUST ADD THIS
    )

    # -------------------- TRAINER -------------------- #
    print("Initializing Trainer...")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config
    )

    # -------------------- TRAIN -------------------- #
    print("Starting Training...")
    trainer.fit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    main(args.config)
