from rdkit import Chem
import torch
from torch_geometric.data import Data
import numpy as np

ATOM_LIST = ["H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]

def atom_features(atom):
    # One-hot for atom type
    atom_type = atom.GetSymbol()
    atom_type_feature = [int(atom_type == element) for element in ATOM_LIST]

    features = atom_type_feature + [
        atom.GetAtomicNum(),
        atom.GetTotalNumHs(includeNeighbors=True),
        atom.GetTotalDegree(),
        atom.GetFormalCharge(),
        int(atom.GetIsAromatic()),
        int(atom.IsInRing()),
        atom.GetHybridization().real,
    ]

    return torch.tensor(features, dtype=torch.float32)

def bond_features(bond):
    bt = bond.GetBondType()
    bond_type = [
        bt == Chem.rdchem.BondType.SINGLE,
        bt == Chem.rdchem.BondType.DOUBLE,
        bt == Chem.rdchem.BondType.TRIPLE,
        bt == Chem.rdchem.BondType.AROMATIC,
    ]
    return torch.tensor(bond_type, dtype=torch.float32)

def smiles_to_pyg_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    atom_feats = []
    for atom in mol.GetAtoms():
        atom_feats.append(atom_features(atom))

    # Init empty lists
    edge_index = []
    edge_attr = []

    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()

        edge_index.append([i, j])
        edge_index.append([j, i])
        edge_attr.append(bond_features(bond))
        edge_attr.append(bond_features(bond))

    # ---- FIX HERE ----
    if len(edge_index) == 0:
        # STILL create tensors to prevent KeyError
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr  = torch.empty((0, 4), dtype=torch.float32)  # 4 = bond features
    else:
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.stack(edge_attr, dim=0)

    x = torch.stack(atom_feats)

    # ALWAYS return edge_attr!
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
