import torch
import deepchem as dc
from rdkit import RDLogger, Chem
import numpy as np
from torch_geometric.data import Data
RDLogger.DisableLog('rdApp.*')

data = dc.molnet.load_tox21()
tasks, datasets, transformers = data

train_dataset, valid_dataset, test_dataset = datasets

print("Tasks:", tasks)
print("Train size:", len(train_dataset))
print("Valid size:", len(valid_dataset))
print("Test size:", len(test_dataset))

def _print_dataset_preview(name, dataset, n=5):
    print(f"\n--- {name.upper()} DATASET PREVIEW (first {n}) ---")
    try:
        ids = getattr(dataset, 'ids', None)
        if ids is not None:
            print(f"IDs/sample SMILES (first {n}): {ids[:n]}")
        if hasattr(dataset, 'y') and dataset.y is not None:
            print(f"Labels shape: {getattr(dataset, 'y').shape}")
            try:
                print(f"First {n} labels:\n{dataset.y[:n]}")
            except Exception:
                pass
        if hasattr(dataset, 'X') and dataset.X is not None:
            print(f"Feature X type: {type(dataset.X)}; preview length: {len(dataset.X) if hasattr(dataset.X, '__len__') else 'N/A'}")
    except Exception as e:
        print(f"Could not preview dataset {name}: {e}")


# Show previews for each split
_print_dataset_preview('train', train_dataset, n=5)
_print_dataset_preview('valid', valid_dataset, n=5)
_print_dataset_preview('test', test_dataset, n=5)
# print("\ndata :", data)
# print("\ndatasets :", datasets)
# print("\ntrain: ", train_dataset)
# print("\nvalid: ", valid_dataset)
print("\ntest: ", test_dataset)

# Get detailed information about test_dataset
print("\n" + "="*60)
print("DETAILED TEST DATASET ANALYSIS")
print("="*60)

print(f"Test dataset type: {type(test_dataset)}")
print(f"Test dataset length: {len(test_dataset)}")

# Check available attributes and methods
print(f"\nAvailable attributes: {[attr for attr in dir(test_dataset) if not attr.startswith('_')]}")

# Get first sample to understand structure
if len(test_dataset) > 0:
    # Use itersamples() to get individual samples
    sample_iter = test_dataset.itersamples()
    sample = next(sample_iter)
    print(f"\nFirst sample type: {type(sample)}")
    print(f"First sample attributes: {[attr for attr in dir(sample) if not attr.startswith('_')]}")
    
    # Try to access common attributes
    try:
        print(f"Sample X shape: {getattr(sample, 'X', 'Not found')}")
        print(f"Sample y shape: {getattr(sample, 'y', 'Not found')}")
        print(f"Sample w shape: {getattr(sample, 'w', 'Not found')}")
        print(f"Sample ids: {getattr(sample, 'ids', 'Not found')}")
    except Exception as e:
        print(f"Error accessing sample attributes: {e}")
    
    # Check if it's a ConvMol (graph-based)
    if hasattr(sample, 'GetConvMol'):
        conv_mol = sample.GetConvMol()
        print(f"ConvMol type: {type(conv_mol)}")
        print(f"ConvMol num atoms: {conv_mol.GetNumAtoms()}")
        print(f"ConvMol num bonds: {conv_mol.GetNumBonds()}")

# Check dataset-level attributes
print(f"\nDataset X shape: {getattr(test_dataset, 'X', 'Not found')}")
if hasattr(test_dataset, 'X') and test_dataset.X is not None:
    print(f"Dataset X type: {type(test_dataset.X)}")
    try:
        print(f"Dataset X shape: {test_dataset.X.shape}")
    except:
        print(f"Dataset X length: {len(test_dataset.X)}")

print(f"Dataset y shape: {getattr(test_dataset, 'y', 'Not found')}")
if hasattr(test_dataset, 'y') and test_dataset.y is not None:
    print(f"Dataset y type: {type(test_dataset.y)}")
    try:
        print(f"Dataset y shape: {test_dataset.y.shape}")
    except:
        print(f"Dataset y length: {len(test_dataset.y)}")

print(f"Dataset w shape: {getattr(test_dataset, 'w', 'Not found')}")
if hasattr(test_dataset, 'w') and test_dataset.w is not None:
    print(f"Dataset w type: {type(test_dataset.w)}")
    try:
        print(f"Dataset w shape: {test_dataset.w.shape}")
    except:
        print(f"Dataset w length: {len(test_dataset.w)}")

print(f"Dataset ids: {getattr(test_dataset, 'ids', 'Not found')}")
if hasattr(test_dataset, 'ids') and test_dataset.ids is not None:
    print(f"Dataset ids type: {type(test_dataset.ids)}")
    print(f"Dataset ids length: {len(test_dataset.ids)}")
    print(f"First few ids: {test_dataset.ids[:3] if len(test_dataset.ids) > 3 else test_dataset.ids}")

# Analyze labels (y) in detail
print(f"\n" + "="*40)
print("LABEL ANALYSIS")
print("="*40)
if hasattr(test_dataset, 'y') and test_dataset.y is not None:
    y_data = test_dataset.y
    print(f"Labels shape: {y_data.shape}")
    print(f"Labels dtype: {y_data.dtype}")
    print(f"Labels range: [{y_data.min():.3f}, {y_data.max():.3f}]")
    
    # Check for NaN values
    nan_count = np.isnan(y_data).sum()
    print(f"NaN values in labels: {nan_count} ({nan_count/y_data.size*100:.1f}%)")
    
    # Check for missing labels (represented as -1 or similar)
    missing_count = (y_data == -1).sum() if y_data.dtype in [np.int32, np.int64] else 0
    print(f"Missing labels (-1): {missing_count}")
    
    # Per-task statistics
    print(f"\nPer-task label statistics:")
    for i, task in enumerate(tasks):
        task_labels = y_data[:, i]
        valid_mask = ~np.isnan(task_labels)
        if valid_mask.sum() > 0:
            pos_count = (task_labels == 1).sum()
            neg_count = (task_labels == 0).sum()
            nan_count = np.isnan(task_labels).sum()
            print(f"  {task}: +{pos_count}, -{neg_count}, NaN:{nan_count}")

# Analyze weights (w) 
print(f"\n" + "="*40)
print("WEIGHT ANALYSIS")
print("="*40)
if hasattr(test_dataset, 'w') and test_dataset.w is not None:
    w_data = test_dataset.w
    print(f"Weights shape: {w_data.shape}")
    print(f"Weights dtype: {w_data.dtype}")
    print(f"Weights range: [{w_data.min():.3f}, {w_data.max():.3f}]")
    
    zero_weights = (w_data == 0).sum()
    print(f"Zero weights: {zero_weights} ({zero_weights/w_data.size*100:.1f}%)")

# Analyze features (X)
print(f"\n" + "="*40)
print("FEATURE ANALYSIS")
print("="*40)
if hasattr(test_dataset, 'X') and test_dataset.X is not None:
    X_data = test_dataset.X
    print(f"Features shape: {X_data.shape}")
    print(f"Features dtype: {X_data.dtype}")
    print(f"Features range: [{X_data.min():.3f}, {X_data.max():.3f}]")
    
    # For ECFP fingerprints, check sparsity
    if X_data.shape[1] == 1024:  # Typical ECFP size
        sparsity = (X_data == 0).sum() / X_data.size
        print(f"Feature sparsity: {sparsity:.1f}% zeros")
        print("This appears to be ECFP fingerprints (1024-bit)")

# Check for SMILES if available
if hasattr(test_dataset, 'smiles'):
    print(f"Dataset has SMILES: {len(test_dataset.smiles)} entries")
    print(f"First SMILES: {test_dataset.smiles[0] if len(test_dataset.smiles) > 0 else 'None'}")
elif hasattr(test_dataset, 'ids'):
    print("Checking if ids contain SMILES...")
    try:
        from rdkit import Chem
        sample_smiles = test_dataset.ids[0]
        mol = Chem.MolFromSmiles(sample_smiles)
        if mol:
            print(f"IDs appear to be SMILES strings")
            print(f"First SMILES: {sample_smiles}")
            print(f"Molecule has {mol.GetNumAtoms()} atoms, {mol.GetNumBonds()} bonds")
        else:
            print("IDs don't appear to be valid SMILES")
    except Exception as e:
        print(f"Could not check SMILES: {e}")


def convert_deepchem_to_pyg_graphs(dataset, tasks, verbose=True):
    """
    Convert DeepChem dataset to PyTorch Geometric graph format
    
    Args:
        dataset: DeepChem DiskDataset
        tasks: List of task names
        verbose: Whether to print progress
        
    Returns:
        List of PyTorch Geometric Data objects
    """
    graphs = []
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"CONVERTING {len(dataset)} MOLECULES TO GRAPH FORMAT")
        print(f"{'='*60}")
        # Dataset preview inside converter
        try:
            ids = getattr(dataset, 'ids', None)
            if ids is not None:
                print(f"  Dataset IDs preview: {ids[:10]}")
        except Exception:
            pass
        try:
            if hasattr(dataset, 'y') and dataset.y is not None:
                print(f"  Dataset labels preview (first 5):\n{dataset.y[:5]}")
        except Exception:
            pass
    
    for idx in range(len(dataset)):
        try:
            # Get SMILES from dataset IDs
            smiles = dataset.ids[idx]
            
            # Handle multi-molecule SMILES by taking the first molecule
            if '.' in smiles:
                smiles = smiles.split('.')[0]
            
            # Convert SMILES to RDKit molecule
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                if verbose:
                    print(f"  ⚠ Failed to parse SMILES: {smiles}")
                continue
            
            # Get labels for this molecule
            labels = torch.FloatTensor(dataset.y[idx])
            
            # Extract node features (atom properties)
            node_features = []
            for atom in mol.GetAtoms():
                features = [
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
                    atom.GetTotalNumHs(),                   # Total hydrogens
                    atom.GetMass(),                         # Atomic mass
                    atom.GetExplicitValence(),              # Explicit valence
                    atom.GetImplicitValence(),              # Implicit valence (duplicate, but keeping for compatibility)
                    atom.GetNumRadicalElectrons(),          # Radical electrons
                    atom.GetIsotope()                       # Isotope
                ]
                node_features.append(features)
            
            # Convert to tensor and ensure 16D features
            node_features = torch.FloatTensor(node_features)
            if node_features.shape[1] < 16:
                padding = torch.zeros(node_features.shape[0], 16 - node_features.shape[1])
                node_features = torch.cat([node_features, padding], dim=1)
            node_features = node_features[:, :16]  # Ensure exactly 16D
            
            # Extract edge indices and features
            edge_indices = []
            edge_features = []
            
            for bond in mol.GetBonds():
                start = bond.GetBeginAtomIdx()
                end = bond.GetEndAtomIdx()
                
                # Add both directions for undirected graph
                edge_indices.extend([[start, end], [end, start]])
                
                # Bond features
                bond_type = bond.GetBondTypeAsDouble()
                is_conjugated = bond.GetIsConjugated()
                is_in_ring = bond.IsInRing()
                
                bond_features = [bond_type, is_conjugated, is_in_ring]
                edge_features.extend([bond_features, bond_features])  # Same for both directions
            
            if edge_indices:
                edge_index = torch.LongTensor(edge_indices).t()
                edge_attr = torch.FloatTensor(edge_features)
            else:
                # Single atom molecule
                edge_index = torch.zeros(2, 0, dtype=torch.long)
                edge_attr = torch.zeros(0, 3, dtype=torch.float)
            
            # Create PyTorch Geometric Data object
            graph = Data(
                x=node_features,
                edge_index=edge_index,
                edge_attr=edge_attr,
                y=labels,
                smiles=smiles,
                num_nodes=len(node_features),
                num_edges=edge_index.shape[1] if edge_index.numel() > 0 else 0
            )
            
            graphs.append(graph)
                # Per-molecule logging: show details for first few molecules, then periodic progress
                if verbose:
                    if idx < 10:
                        try:
                            sample_lbl = labels.numpy() if isinstance(labels, torch.Tensor) else labels
                            print(f"  [{idx}] SMILES: {smiles} | nodes={graph.num_nodes} | edges={graph.num_edges} | labels={sample_lbl}")
                        except Exception:
                            print(f"  [{idx}] SMILES: {smiles} | nodes={graph.num_nodes} | edges={graph.num_edges}")
                    elif (idx + 1) % 100 == 0:
                        print(f"  Processed {idx + 1}/{len(dataset)} molecules")
                
        except Exception as e:
            if verbose:
                print(f"  ⚠ Error processing molecule {idx}: {e}")
            continue
    
    if verbose:
        print(f"✓ Successfully converted {len(graphs)} molecules to graph format")
        if len(graphs) > 0:
            sample_graph = graphs[0]
            print(f"  Sample graph: {sample_graph.num_nodes} nodes, {sample_graph.num_edges} edges")
            print(f"  Node features shape: {sample_graph.x.shape}")
            print(f"  Edge index shape: {sample_graph.edge_index.shape}")
            print(f"  Labels shape: {sample_graph.y.shape}")
    
    return graphs


# Convert all datasets to graph format
print(f"\n{'='*80}")
print("STARTING CONVERSION OF ALL TOX21 DATASETS TO PYTORCH GEOMETRIC GRAPHS")
print(f"{'='*80}")

datasets_to_convert = [
    ('train', train_dataset),
    ('valid', valid_dataset), 
    ('test', test_dataset)
]

for name, dataset in datasets_to_convert:
    print(f"\n{'='*60}")
    print(f"CONVERTING {name.upper()} DATASET TO PYTORCH GEOMETRIC GRAPHS")
    print(f"{'='*60}")
    
    graphs = convert_deepchem_to_pyg_graphs(dataset, tasks, verbose=True)
    
    print(f"\nConversion complete!")
    print(f"Number of graphs: {len(graphs)}")
    
    # Save the graphs
    import os
    save_dir = "data/tox21/graphs"
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{name}_graphs.pt")
    torch.save(graphs, save_path)
    print(f"Saved {name} graphs to {save_path}")
    
    # Show some statistics
    if graphs:
        num_nodes = [g.num_nodes for g in graphs]
        num_edges = [g.num_edges for g in graphs]
        
        print(f"\n{name.upper()} Graph Statistics:")
        print(f"  Average nodes per graph: {np.mean(num_nodes):.1f}")
        print(f"  Average edges per graph: {np.mean(num_edges):.1f}")
        print(f"  Max nodes: {max(num_nodes)}")
        print(f"  Max edges: {max(num_edges)}")
        print(f"  Node feature dimension: {graphs[0].x.shape[1]}")
        print(f"  Label dimension: {graphs[0].y.shape[0]}")


print(f"\n{'='*80}")
print("ALL TOX21 DATASETS SUCCESSFULLY CONVERTED TO PYTORCH GEOMETRIC GRAPHS!")
print("Graph datasets saved in: data/tox21/graphs/")
print(f"{'='*80}")

# print("\nTasks:", tasks)
# Tasks: ['NR-AR', 'NR-AR-LBD', 'NR-AhR', 'NR-Aromatase', 'NR-ER', 'NR-ER-LBD', 'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP', 'SR-p53']

# print("\nTransformers:", transformers)
# Transformers: [<deepchem.trans.transformers.BalancingTransformer object at 0x103188fd0>]
print("=" * 60)

# data = torch.load("/Users/pema/Desktop/tox21-gnn/Transformer copy/data/tox21/tox21/processed/data.pt", map_location="cpu")
# print(type(data))


# print(len(data))
# for i, item in enumerate(data):
#     print(f"Item {i}: {type(item)}")


# d1, d2, cls = data
# print("\nDict 1 keys:", d1.keys())
# print("Dict 2 keys:", d2.keys())
# print("Class:", cls)


# print("\nDetails of Dict 1 and Dict 2:")
# for k,v in d1.items():
#     print("d1", k, type(v), getattr(v, "shape", None))

# for k,v in d2.items():
#     print("d2", k, type(v), getattr(v, "shape", None))


# print(d1.keys())
# print(d2.keys())
# print(cls)
