import os
import torch
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib.pyplot as plt
import pandas as pd

from .metrics import compute_tox21_metrics


class Trainer:
    def __init__(self, model, train_loader, val_loader, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config

        self.device = torch.device(config["training"]["device"])
        self.model.to(self.device)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config["training"]["lr"],
            weight_decay=config["training"]["weight_decay"],
        )

        self.epochs = config["training"]["max_epochs"]
        self.checkpoint_dir = config["training"].get("checkpoint_dir", "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        self.early_stopping_patience = config["training"].get(
            "early_stopping_patience", 10
        )

        # where to save curves & csvs
        self.results_dir = self.config["training"].get("results_dir", "results")
        os.makedirs(self.results_dir, exist_ok=True)

        # history for plots / paper
        self.history = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "val_auc": [],
        }

    # ----------------------------------------------------------
    # 🔥 TRAIN ONE EPOCH
    # ----------------------------------------------------------
    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0

        for batch in tqdm(self.train_loader, desc=f"Epoch {epoch} [Train]"):
            batch = batch.to(self.device)
            self.optimizer.zero_grad()

            loss = self.model.training_step(batch)
            if loss is None or torch.isnan(loss):
                continue

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / max(1, len(self.train_loader))
        print(f"📉 Epoch {epoch} | Train Loss: {avg_loss:.4f}")
        return avg_loss

    # ----------------------------------------------------------
    # 🧪 VALIDATION (AUC + LOSS)
    # ----------------------------------------------------------
    def evaluate(self, loader):
        self.model.eval()
        total_loss = 0
        all_preds, all_labels = [], []

        num_tasks = self.model.fc.out_features

        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device)
                logits = self.model(batch)
                y = batch.y.float()

                # fix label shape: [N*12] -> [N, 12]
                if y.dim() == 1:
                    y = y.view(logits.size(0), num_tasks)

                # mask NaNs
                mask = ~torch.isnan(y)
                if mask.sum() == 0:
                    continue

                y_clean = torch.nan_to_num(y, nan=0.0)

                loss = F.binary_cross_entropy_with_logits(
                    logits, y_clean, reduction="none"
                )
                loss = loss[mask].mean()
                total_loss += loss.item()

                all_preds.append(torch.sigmoid(logits).cpu())
                all_labels.append(y.cpu())

        if len(all_preds) == 0:
            return float("nan"), 0.0

        all_preds = torch.cat(all_preds)
        all_labels = torch.cat(all_labels)

        avg_loss = total_loss / max(1, len(loader))

        # compute_tox21_metrics returns a float (mean AUC)
        val_auc = compute_tox21_metrics(all_labels.numpy(), all_preds.numpy())
        return avg_loss, val_auc

    # ----------------------------------------------------------
    # 🚀 TRAINING LOOP WITH EARLY STOPPING + HISTORY
    # ----------------------------------------------------------
    def fit(self):
        print(f"Training on device: {self.device}")
        best_val_auc = -1.0
        best_epoch = 0
        patience_counter = 0

        for epoch in range(1, self.epochs + 1):
            train_loss = self.train_epoch(epoch)
            val_loss, val_auc = self.evaluate(self.val_loader)

            # log
            self.history["epoch"].append(epoch)
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_auc"].append(val_auc)

            print(
                f"Epoch {epoch:03d} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val AUC: {val_auc:.4f}"
            )

            # ---- Save best model ----
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_epoch = epoch
                patience_counter = 0

                ckpt_path = os.path.join(self.checkpoint_dir, "best_model.pt")
                torch.save(self.model.state_dict(), ckpt_path)
                print(f"💾 Saved BEST model (epoch {epoch}) → {ckpt_path}")
            else:
                patience_counter += 1

            # ---- EARLY STOPPING ----
            if patience_counter >= self.early_stopping_patience:
                print(
                    f"⏹ Early stopping at epoch {epoch} "
                    f"(best epoch {best_epoch} | AUC {best_val_auc:.4f})"
                )
                break

        print(f"🏁 DONE — Best Val AUC: {best_val_auc:.4f} at epoch {best_epoch}")
        self._save_history()

    # ----------------------------------------------------------
    # 📊 SAVE TRAINING HISTORY & PLOTS
    # ----------------------------------------------------------
    def _save_history(self):
        df = pd.DataFrame(self.history)
        csv_path = os.path.join(self.results_dir, "training_history.csv")
        df.to_csv(csv_path, index=False)
        print(f"📄 Saved training history → {csv_path}")

        # Plot curves
        epochs = df["epoch"].values

        plt.figure(figsize=(8, 5))
        plt.plot(epochs, df["train_loss"], label="Train Loss")
        plt.plot(epochs, df["val_loss"], label="Val Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training vs Validation Loss")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        loss_path = os.path.join(self.results_dir, "loss_curves.png")
        plt.savefig(loss_path, dpi=300)
        plt.close()
        print(f"📊 Saved loss curves → {loss_path}")

        plt.figure(figsize=(8, 5))
        plt.plot(epochs, df["val_auc"], marker="o", label="Val AUC")
        plt.xlabel("Epoch")
        plt.ylabel("ROC-AUC")
        plt.title("Validation ROC-AUC over Epochs")
        plt.ylim(0.0, 1.0)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        auc_path = os.path.join(self.results_dir, "val_auc_curve.png")
        plt.savefig(auc_path, dpi=300)
        plt.close()
        print(f"📈 Saved Val AUC curve → {auc_path}")
