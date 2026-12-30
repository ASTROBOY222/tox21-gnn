"""
DeepChem Tox21 Dataset Loader and Converter to PyTorch Geometric Format

This module fetches the Tox21 dataset from DeepChem and converts it to
PyTorch Geometric graph format for use with TransformerConv GNN models.

Dependencies:
    - deepchem
    - torch
    - torch_geometric
    - rdkit
"""

import os
import numpy as np
import torch
from pathlib import Path
from typing import Tuple, List, Dict
import deepchem as dc
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from torch_geometric.data import Data, DataLoader
import pickle


class Tox21DatasetLoader:
    """Load and process Tox21 dataset from DeepChem"""
    
    # 12 Tox21 assay tasks
    TASKS = [
        'NR-AR', 'NR-AR-LBD', 'NR-AhR', 'NR-Aromatase',
        'NR-ER', 'NR-ER-LBD', 'NR-PPAR-gamma', 'SR-ARE',
        'SR-ATAD5', 'SR-HSE', 'SR-MMP', 'SR-p53'
    ]
    
    def __init__(self, 
                 data_dir: str = "data/tox21",
                 featurizer: str = "GraphConv",
                 reload: bool = False,
                 verbose: bool = True):
        """
        Initialize Tox21 dataset loader
        
        Args:
            data_dir (str): Directory to save/load dataset
            featurizer (str): DeepChem featurizer type ('GraphConv', 'ECFP', 'RDKit')
            reload (bool): Force reload from source
            verbose (bool): Print progress information
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.featurizer = featurizer
        self.reload = reload
        self.verbose = verbose
        self.dataset = None
        self.splitter = None
        
    def load_deepchem_dataset(self) -> Tuple[dc.data.Dataset, List[str]]:
        """
        Load Tox21 dataset from DeepChem
        
        Returns:
            Tuple containing:
                - dataset: DeepChem Dataset object
                - tasks: List of task names
        """
        if self.verbose:
            print("=" * 60)
            print("LOADING TOX21 DATASET FROM DEEPCHEM")
            print("=" * 60)
        
        try:
            # Load dataset using DeepChem's built-in loader
            # GraphConv featurizer causes inhomogeneous shape errors
            # Use ECFP or RDKit instead
            featurizer_to_use = self.featurizer if self.featurizer in ["ECFP", "RDKit"] else "ECFP"
            
            if self.verbose and featurizer_to_use != self.featurizer:
                print(f"  Using {featurizer_to_use} instead of {self.featurizer}")
            
            loader = dc.molnet.load_tox21(
                featurizer=featurizer_to_use,
                reload=self.reload,
                data_dir=str(self.data_dir)
            )
            
            tasks, datasets, transformers = loader
            train_dataset, valid_dataset, test_dataset = datasets
            
            if self.verbose:
                print(f"✓ Successfully loaded Tox21 dataset")
                print(f"  - Tasks: {len(tasks)}")
                print(f"  - Train samples: {len(train_dataset)}")
                print(f"  - Valid samples: {len(valid_dataset)}")
                print(f"  - Test samples: {len(test_dataset)}")
                print(f"  - Total samples: {len(train_dataset) + len(valid_dataset) + len(test_dataset)}")
            
            return (train_dataset, valid_dataset, test_dataset), tasks, transformers
            
        except Exception as e:
            print(f"✗ Error loading dataset: {e}")
            raise
    
    def extract_smiles(self, dataset: dc.data.Dataset) -> List[str]:
        """
        Extract SMILES strings from dataset
        
        Args:
            dataset: DeepChem                                                                                                                                                                                                  ..
            
        Returns:
            List of SMILES strings
        """
        smiles_list = []
        
        for i in range(len(dataset)):
            sample = dataset[i]
            # DeepChem stores SMILES in different ways depending on featurizer
            # Try multiple approaches
            if hasattr(sample, 'smiles'):
                smiles_list.append(sample.smiles)
            elif hasattr(dataset, 'smiles'):
                smiles_list.append(dataset.smiles[i])
            elif hasattr(dataset, 'ids'):
                # IDs might be SMILES for some datasets
                smiles_list.append(dataset.ids[i])
            else:
                smiles_list.append(f"mol_{i}")
        
        return smiles_list
    
    def compute_rdkit_features(self, smiles: str) -> np.ndarray:
        """
        Compute RDKit molecular descriptors
        
        Args:
            smiles (str): SMILES string
            
        Returns:
            numpy array of features (5D)
        """
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return np.zeros(5)
            
            # Compute 5 key molecular descriptors
            features = np.array([
                Descriptors.MolWt(mol),              # Molecular weight
                Descriptors.LogP(mol),               # LogP (lipophilicity)
                Descriptors.NumHDonors(mol),         # H-bond donors
                Descriptors.NumHAcceptors(mol),      # H-bond acceptors
                Descriptors.TPSA(mol)                # Topological polar surface area
            ], dtype=np.float32)
            
            # Normalize to [0, 1] range
            max_values = np.array([500, 10, 15, 20, 200], dtype=np.float32)
            features = np.clip(features / max_values, 0, 1)
            
            return features
        except Exception as e:
            if self.verbose:
                print(f"  ⚠ Could not compute RDKit features for {smiles}: {e}")
            return np.zeros(5)
    
    def convert_to_pyg_graphs(self, 
                             datasets: Tuple,
                             tasks: List[str],
                             split_names: List[str] = None) -> Dict[str, List[Data]]:
        """
        Convert DeepChem dataset to PyTorch Geometric format
        
        Args:
            datasets: Tuple of (train, valid, test) DeepChem datasets
            tasks: List of task names
            split_names: Names for dataset splits (default: ['train', 'valid', 'test'])
            
        Returns:
            Dictionary mapping split names to lists of PyG Data objects
        """
        if split_names is None:
            split_names = ['train', 'valid', 'test']
        
        pyg_graphs = {}
        
        for split_name, dataset in zip(split_names, datasets):
            if self.verbose:
                print(f"\n{'=' * 60}")
                print(f"CONVERTING {split_name.upper()} SPLIT")
                print(f"{'=' * 60}")
            
            graphs = []
            
            for idx in range(len(dataset)):
                try:
                    sample = dataset[idx]
                    
                    # Extract features and labels
                    if self.featurizer == "GraphConv":
                        # GraphConv returns ConvMol objects
                        node_features = torch.FloatTensor(sample.GetConvMol().GetNumAtoms(), 75)
                        # Extract atom features
                        for atom_idx in range(sample.GetConvMol().GetNumAtoms()):
                            atom_features = sample.GetConvMol().GetAtomFeatures(atom_idx)
                            node_features[atom_idx] = torch.FloatTensor(atom_features)
                        
                        # Get adjacency matrix
                        adj_matrix = sample.GetConvMol().GetAdjacencyMatrix()
                        edge_index = torch.LongTensor(np.array(np.nonzero(adj_matrix)))
                    else:
                        # For other featurizers, use molecular features
                        mol = Chem.MolFromSmiles(sample.smiles) if hasattr(sample, 'smiles') else None
                        if mol is None:
                            continue
                        
                        # Use RDKit to compute features
                        node_features = torch.FloatTensor(
                            self._get_atom_features(mol)
                        )
                        edge_index = torch.LongTensor(
                            self._get_edge_indices(mol)
                        )
                    
                    # Get labels (multi-task)
                    y = torch.FloatTensor(sample.y).view(-1)
                    
                    # Get RDKit molecular features
                    smiles = sample.smiles if hasattr(sample, 'smiles') else f"mol_{idx}"
                    rdkit_feats = torch.FloatTensor(self.compute_rdkit_features(smiles)).unsqueeze(0)
                    
                    # Create PyG Data object
                    graph = Data(
                        x=node_features,
                        edge_index=edge_index,
                        y=y,
                        rdkit_features=rdkit_feats,
                        smiles=smiles,
                        split=split_name
                    )
                    
                    graphs.append(graph)
                    
                    if (idx + 1) % 100 == 0 and self.verbose:
                        print(f"  Processed {idx + 1}/{len(dataset)} molecules")
                
                except Exception as e:
                    if self.verbose:
                        print(f"  ⚠ Error processing molecule {idx}: {e}")
                    continue
            
            pyg_graphs[split_name] = graphs
            
            if self.verbose:
                print(f"✓ Converted {len(graphs)} molecules to PyG format")
        
        return pyg_graphs
    
    def _get_atom_features(self, mol) -> np.ndarray:
        """
        Extract atom-level features from RDKit molecule
        
        Args:
            mol: RDKit Mol object
            
        Returns:
            numpy array of shape (num_atoms, feature_dim)
        """
        num_atoms = mol.GetNumAtoms()
        atom_features = []
        
        for atom_idx in range(num_atoms):
            atom = mol.GetAtomWithIdx(atom_idx)
            
            features = np.array([
                atom.GetAtomicNum(),                    # Atomic number
                atom.GetDegree(),                       # Degree
                atom.GetTotalDegree(),                  # Total degree
                atom.GetFormalCharge(),                 # Formal charge
                atom.GetNumExplicitHs(),                # Explicit hydrogens
                atom.GetImplicitValence(),              # Implicit valence
                atom.IsInRing(),                        # Is in ring
                atom.GetChiralTag(),                    # Chirality
                atom.GetHybridization(),                # Hybridization
                atom.GetIsAromatic(),                   # Is aromatic
            ], dtype=np.float32)
            
            atom_features.append(features)
        
        # Pad if needed
        atom_features = np.array(atom_features, dtype=np.float32)
        if atom_features.shape[1] < 17:
            padding = np.zeros((num_atoms, 17 - atom_features.shape[1]), dtype=np.float32)
            atom_features = np.hstack([atom_features, padding])
        
        return atom_features[:, :17]  # Ensure 17D features
    
    def _get_edge_indices(self, mol) -> np.ndarray:
        """
        Extract bond information as edge indices
        
        Args:
            mol: RDKit Mol object
            
        Returns:
            numpy array of shape (2, num_edges) for undirected edges
        """
        edges = []
        
        for bond in mol.GetBonds():
            start = bond.GetBeginAtomIdx()
            end = bond.GetEndAtomIdx()
            
            # Add both directions for undirected graph
            edges.append([start, end])
            edges.append([end, start])
        
        if len(edges) == 0:
            # Single atom molecule
            return np.zeros((2, 0), dtype=np.int64)
        
        return np.array(edges, dtype=np.int64).T
    
    def save_graphs(self, 
                   pyg_graphs: Dict[str, List[Data]], 
                   save_dir: str = None,
                   tasks: List[str] = None):
        """
        Save PyG graphs to disk
        
        Args:
            pyg_graphs: Dictionary of graph lists
            save_dir: Directory to save graphs
            tasks: List of task names
        """
        if save_dir is None:
            save_dir = str(self.data_dir / "pyg_graphs")
        
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        if self.verbose:
            print(f"\n{'=' * 60}")
            print("SAVING GRAPHS")
            print(f"{'=' * 60}")
        
        # Save each split
        for split_name, graphs in pyg_graphs.items():
            split_path = save_path / split_name
            split_path.mkdir(parents=True, exist_ok=True)
            
            for idx, graph in enumerate(graphs):
                graph_file = split_path / f"graph_{idx}.pt"
                torch.save(graph, graph_file)
            
            if self.verbose:
                print(f"✓ Saved {len(graphs)} graphs to {split_path}")
        
        # Save metadata
        metadata = {
            'num_splits': len(pyg_graphs),
            'splits': {name: len(graphs) for name, graphs in pyg_graphs.items()},
            'tasks': tasks,
            'num_tasks': len(tasks) if tasks else 12,
            'node_feature_dim': 17,
            'rdkit_feature_dim': 5,
        }
        
        metadata_file = save_path / "metadata.pkl"
        with open(metadata_file, 'wb') as f:
            pickle.dump(metadata, f)
        
        if self.verbose:
            print(f"✓ Saved metadata to {metadata_file}")
    
    def run_pipeline(self, save_dir: str = None) -> Dict:
        """
        Run complete pipeline: load → convert → save
        
        Args:
            save_dir: Directory to save processed graphs
            
        Returns:
            Dictionary with dataset statistics
        """
        # Load from DeepChem
        datasets, tasks, transformers = self.load_deepchem_dataset()
        
        # Convert to PyG format
        pyg_graphs = self.convert_to_pyg_graphs(datasets, tasks)
        
        # Save to disk
        self.save_graphs(pyg_graphs, save_dir, tasks)
        
        # Print summary
        if self.verbose:
            print(f"\n{'=' * 60}")
            print("PIPELINE SUMMARY")
            print(f"{'=' * 60}")
            print(f"Total tasks: {len(tasks)}")
            for task in tasks:
                print(f"  - {task}")
            print(f"\nDataset splits:")
            for split_name, graphs in pyg_graphs.items():
                print(f"  - {split_name}: {len(graphs)} molecules")
        
        return {
            'tasks': tasks,
            'splits': {name: len(graphs) for name, graphs in pyg_graphs.items()},
            'transformers': transformers,
        }


def example_usage():
    """Example usage of the Tox21 loader"""
    
    # Initialize loader
    loader = Tox21DatasetLoader(
        data_dir="data/tox21",
        featurizer="GraphConv",
        verbose=True
    )
    
    # Run pipeline
    stats = loader.run_pipeline(save_dir="data/tox21/pyg_graphs")
    
    print("\n✓ Dataset loading complete!")
    print(f"Tasks loaded: {stats['num_tasks']}")


if __name__ == "__main__":
    example_usage()
