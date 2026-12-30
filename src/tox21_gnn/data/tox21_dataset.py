import os
import torch
import numpy as np
import pandas as pd
from torch_geometric.data import InMemoryDataset, Data
from torch_geometric.loader import DataLoader
from rdkit import Chem
from rdkit.Chem import Descriptors

from .smiles_to_graph import smiles_to_pyg_graph
from .scaffold_split import scaffold_split

# ============================================================
# 🔹 RDKit DESCRIPTORS (Global Graph Features)
# ============================================================
def _rdkit_graph_features(mol):
    return torch.tensor([
        Descriptors.MolWt(mol),
        Descriptors.TPSA(mol),
        Descriptors.NumAromaticRings(mol),
        Descriptors.NumHDonors(mol),
        Descriptors.NumHAcceptors(mol),
    ], dtype=torch.float32)

RDKit_FEAT_DIM = 5  # must match your model


# ============================================================
# ⚡ Tox21 DATASET CLASS (PyG-compatible)
# ============================================================
class Tox21Dataset(InMemoryDataset):

    def __init__(self, root):
        self.root = root
        super().__init__(root)

        if os.path.exists(self.processed_paths[0]):
            print("✔ Loading processed dataset…")
            self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)
        else:
            print("📥 Processing Tox21 CSV…")
            self.process()


    @property
    def raw_file_names(self):
        return ["tox21.csv"]

    @property
    def processed_file_names(self):
        return ["processed.pt"]


    # ========================================================
    # 🚀 CSV → GRAPH DATA with   Features
    # ========================================================
    def process(self):
        csv_path = os.path.join(self.root, "tox21.csv")
        if not os.path.exists(csv_path):
            alt_path = os.path.join(self.root, "tox21", "raw", "tox21.csv")
            if os.path.exists(alt_path):
                csv_path = alt_path
            else:
                raise FileNotFoundError(f"❌ CSV not found at {csv_path} or {alt_path}")

        df = pd.read_csv(csv_path)
        label_cols = df.columns[:12]  # First 12 columns = assays

        df = df[df["smiles"].notna()].copy()
        df["smiles"] = df["smiles"].astype(str)

        data_list = []
        for _, row in df.iterrows():
            smi = row["smiles"]
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue

            pyg_graph = smiles_to_pyg_graph(smi)
            if pyg_graph is None:
                continue

            # 12 assay labels
            label_tensor = torch.tensor(
                row[label_cols].fillna(np.nan).values, dtype=torch.float32
            )

            # 🔥 Expand RDKit features for ALL nodes!
            rdkit_vec = _rdkit_graph_features(mol).unsqueeze(0)               # shape (1, 5)
            rdkit_expanded = rdkit_vec.repeat(pyg_graph.x.size(0), 1)        # shape (num_nodes, 5)

            # 👇 Create FINAL PyG Data object
            data = Data(
                x=pyg_graph.x,
                edge_index=pyg_graph.edge_index,
                y=label_tensor,
                smiles=smi,
                rdkit_feats=rdkit_expanded  # shape (num_nodes, 5)
            )

            data_list.append(data)

        print(f"✔ Converted {len(data_list)} valid molecules.")

        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])
        self.data, self.slices = data, slices


# ============================================================
# 🚀 DATA MODULE
# ============================================================
class Tox21DataModule:
    def __init__(self, root, batch_size, num_workers, train_ratio, val_ratio, seed=42):
        self.root = root
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.seed = seed

    def setup(self):
        dataset = Tox21Dataset(self.root)

        train_data, val_data, test_data = scaffold_split(
            dataset,
            train_ratio=self.train_ratio,
            val_ratio=self.val_ratio,
        )

        print(f"📊 Split → Train: {len(train_data)} | Val: {len(val_data)} | Test: {len(test_data)}")

        train_loader = DataLoader(train_data, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=self.batch_size, shuffle=False)
        test_loader = DataLoader(test_data, batch_size=self.batch_size, shuffle=False)

        return train_loader, val_loader, test_loader
