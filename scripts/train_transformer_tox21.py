#!/usr/bin/env python3
"""
Training script for Transformer-based GNN on Tox21
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import argparse
import yaml
import torch

from tox21_gnn.data.tox21_dataset import Tox21DataModule
from tox21_gnn.models.transformer_gnn import MultiTaskTransformerGNN
from tox21_gnn.training.trainer import Trainer
from tox21_gnn.utils.seed import seed_everything


def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main(config_path, output_dir="checkpoints_transformer"):
    config = load_config(config_path)
    print(f"✨ Loaded config for experiment: {config['experiment_name']}")
    print(f"📁 Model outputs will be saved to: {output_dir}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Set seed for reproducibility
    seed_everything(42)

    # ==================== DATA MODULE ====================
    print("\n📊 Initializing Data Module...")
    data_module = Tox21DataModule(
        root=config["data"]["root"],
        batch_size=config["data"]["batch_size"],
        num_workers=config["data"]["num_workers"],
        train_ratio=config["data"]["train_ratio"],
        val_ratio=config["data"]["val_ratio"],
        seed=42
    )
    train_loader, val_loader, test_loader = data_module.setup()

    # ==================== DEBUG BATCH ====================
    print("\n🔍 Inspecting first batch...")
    sample = next(iter(train_loader))
    print(f"  ✓ Node features shape: {sample.x.shape}")
    print(f"  ✓ Edge indices shape: {sample.edge_index.shape}")
    print(f"  ✓ Labels shape: {sample.y.shape}")
    print(f"  ✓ Batch size: {sample.x.size(0)} nodes across {sample.num_graphs} molecules")
    
    if hasattr(sample, "rdkit_feats"):
        print(f"  ✓ RDKit features shape: {sample.rdkit_feats.shape}")
    
    has_nans = torch.isnan(sample.y).any()
    print(f"  ✓ Labels contain NaNs: {has_nans}")

    # ==================== TRANSFORMER MODEL ====================
    print("\n🤖 Initializing Transformer GNN...")
    model = MultiTaskTransformerGNN(
        num_node_features=config["model"]["num_node_features"],
        num_tasks=config["model"]["num_tasks"],
        hidden_dim=config["model"].get("hidden_dim", 128),
        num_heads=config["model"].get("num_heads", 8),
        num_layers=config["model"].get("num_layers", 3),
        dropout=config["model"].get("dropout", 0.3),
        use_rdkit=config["model"].get("use_rdkit", True),
        rdkit_feat_dim=5,
    )
    
    print(f"  ✓ Model: {model}")
    print(f"  ✓ Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ==================== TRAINER ====================
    print("\n⚙️  Initializing Trainer...")
    config["checkpoint_dir"] = output_dir
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config
    )
    print(f"  ✓ Device: {trainer.device}")
    print(f"  ✓ Learning rate: {config['training']['lr']}")
    print(f"  ✓ Max epochs: {config['training']['epochs']}")

    # ==================== TRAINING ====================
    print("\n🚀 Starting Training...\n")
    trainer.fit()
    
    print("\n✅ Training complete!")
    print(f"💾 Best model saved to: {output_dir}/best_model.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train Transformer GNN on Tox21 dataset"
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to config YAML file"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="checkpoints_transformer",
        help="Directory to save model checkpoints"
    )
    
    args = parser.parse_args()
    main(args.config, args.output_dir)
