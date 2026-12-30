# src/tox21_gnn/data/rdkit_features.py
from rdkit import Chem
from rdkit.Chem import Descriptors
import numpy as np

# List of descriptors to use (can add more later)
RDKit_FEATURES = [
    Descriptors.MolWt, Descriptors.NumHAcceptors,
    Descriptors.NumHDonors, Descriptors.TPSA,
    Descriptors.NumRotatableBonds
]

def get_rdkit_feats(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return np.array([f(mol) for f in RDKit_FEATURES], dtype=np.float32)

RDKit_DIM = len(RDKit_FEATURES)  # 👉 Use this in the model
