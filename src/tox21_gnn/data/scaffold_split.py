from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from collections import defaultdict
import numpy as np

def generate_scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(scaffold) if scaffold is not None else None

def scaffold_split(data_list, train_ratio=0.8, val_ratio=0.1):
    scaffolds = defaultdict(list)
    for data in data_list:
        scaf = generate_scaffold(data.smiles)
        scaffolds[scaf].append(data)

    keys = list(scaffolds.keys())
    np.random.shuffle(keys)

    train, val, test = [], [], []
    N = len(keys)
    n_train = int(train_ratio * N)
    n_val = int(val_ratio * N)

    for i, scaf in enumerate(keys):
        if i < n_train: train += scaffolds[scaf]
        elif i < n_train + n_val: val += scaffolds[scaf]
        else: test += scaffolds[scaf]

    return train, val, test
