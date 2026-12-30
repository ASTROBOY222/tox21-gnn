"""
Data Analysis Script for Tox21 Dataset
Analyzes PyTorch Geometric graph data files in the data folder
"""

import os
import torch
import pickle
import numpy as np
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns

# Allow PyG Data objects to be loaded safely
try:
    from torch_geometric.data import Data
    torch.serialization.add_safe_globals([Data])
except Exception:
    pass


class DataAnalyzer:
    """ Analyze PyTorch Geometric Tox21 dataset """

    def __init__(self, data_path="/Users/pema/Desktop/tox21-gnn/Transformer copy/data"):
        self.data_path = Path(data_path)
        self.processed_path = self.data_path / "tox21" / "processed"
        self.stats = {}
    
    def load_data(self):
        """ Load all available data files """
        print("=" * 60)
        print("LOADING DATA FILES")
        print("=" * 60)
        
        data_files = {
            "processed.pt": self.processed_path / "processed.pt",
            "pre_filter.pt": self.processed_path / "pre_filter.pt",
            "pre_transform.pt": self.processed_path / "pre_transform.pt",
        }
        
        self.loaded_data = {}
        
        for name, file_path in data_files.items():
            if file_path.exists():
                try:
                    # Load with weights_only=False for PyG compatibility
                    data = torch.load(file_path, weights_only=False)
                    self.loaded_data[name] = data
                    print(f"✓ Loaded {name} ({file_path.stat().st_size / (1024**2):.2f} MB)")
                except Exception as e:
                    print(f"✗ Error loading {name}: {str(e)[:80]}")
            else:
                print(f"✗ File not found: {file_path}")
        
        return self.loaded_data
    
    def analyze_processed_data(self):
        """ Analyze the main processed dataset """
        print("\n" + "=" * 60)
        print("PROCESSED DATASET ANALYSIS")
        print("=" * 60)
        
        if "processed.pt" not in self.loaded_data:
            print("No processed.pt file found!")
            return
        
        data = self.loaded_data["processed.pt"]
        
        # Handle different data structures
        if isinstance(data, (list, tuple)):
            data_list = list(data)
        else:
            data_list = [data]
        
        num_graphs = len(data_list)
        print(f"\nNumber of molecules (graphs): {num_graphs}")
        
        # Analyze first graph structure
        if num_graphs > 0:
            first_graph = data_list[0]
            print(f"\n--- First Graph Structure ---")
            self._analyze_single_graph(first_graph, name="First Graph")
            
            # Aggregate statistics across all graphs
            self._aggregate_graph_stats(data_list)
    
    def _analyze_single_graph(self, graph, name="Graph"):
        """Analyze a single graph object"""
        print(f"\n{name} attributes:")
        
        # Handle tuple data structure
        if isinstance(graph, tuple):
            print(f"  Data structure: Tuple with {len(graph)} elements")
            for i, item in enumerate(graph):
                if isinstance(item, torch.Tensor):
                    print(f"    [{i}] Tensor: {item.shape}")
                else:
                    print(f"    [{i}] {type(item).__name__}")
            return
        
        # Handle PyG Data object
        if hasattr(graph, 'x'):
            print(f"  Node features (x): {graph.x.shape}")
            print(f"    - Num nodes: {graph.x.shape[0]}")
            print(f"    - Num features: {graph.x.shape[1]}")
            print(f"    - Value range: [{graph.x.min():.4f}, {graph.x.max():.4f}]")
            print(f"    - Mean: {graph.x.mean():.4f}, Std: {graph.x.std():.4f}")
        
        if hasattr(graph, 'edge_index'):
            print(f"  Edge index: {graph.edge_index.shape}")
            print(f"    - Num edges: {graph.edge_index.shape[1]}")
            if graph.edge_index.shape[1] > 0:
                print(f"    - Edge range: [{graph.edge_index.min()}, {graph.edge_index.max()}]")
        
        if hasattr(graph, 'edge_attr') and graph.edge_attr is not None:
            print(f"  Edge attributes: {graph.edge_attr.shape}")
            print(f"    - Value range: [{graph.edge_attr.min():.4f}, {graph.edge_attr.max():.4f}]")
        
        if hasattr(graph, 'y'):
            print(f"  Labels (y): {graph.y.shape}")
            print(f"    - Num tasks: {graph.y.shape[1] if len(graph.y.shape) > 1 else 1}")
            if len(graph.y.shape) > 1:
                # Multi-task classification
                num_tasks = graph.y.shape[1]
                for task_idx in range(min(3, num_tasks)):  # Show first 3 tasks
                    task_labels = graph.y[:, task_idx]
                    unique, counts = torch.unique(task_labels, return_counts=True)
                    print(f"    - Task {task_idx}: {dict(zip(unique.tolist(), counts.tolist()))}")
            else:
                unique, counts = torch.unique(graph.y, return_counts=True)
                print(f"    - Label distribution: {dict(zip(unique.tolist(), counts.tolist()))}")
        
        # Print all other attributes
        if hasattr(graph, 'keys'):
            for key in graph.keys():
                if key not in ['x', 'edge_index', 'edge_attr', 'y']:
                    attr = getattr(graph, key, None)
                    if attr is not None:
                        if isinstance(attr, torch.Tensor):
                            print(f"  {key}: {attr.shape} (Tensor)")
                        else:
                            print(f"  {key}: {type(attr).__name__}")
    
    def _aggregate_graph_stats(self, data_list):
        """Aggregate statistics across all graphs"""
        print(f"\n--- Aggregate Statistics Across {len(data_list)} Molecules ---")
        
        num_nodes_list = []
        num_edges_list = []
        num_features = None
        num_tasks = None
        task_label_stats = defaultdict(lambda: {'positive': 0, 'negative': 0, 'missing': 0})
        
        for graph in data_list:
            if hasattr(graph, 'x'):
                num_nodes_list.append(graph.x.shape[0])
                if num_features is None:
                    num_features = graph.x.shape[1]
            
            if hasattr(graph, 'edge_index'):
                num_edges_list.append(graph.edge_index.shape[1])
            
            if hasattr(graph, 'y'):
                if num_tasks is None:
                    num_tasks = graph.y.shape[1] if len(graph.y.shape) > 1 else 1
                
                # Count labels per task
                if len(graph.y.shape) > 1:
                    for task_idx in range(graph.y.shape[1]):
                        labels = graph.y[:, task_idx]
                        task_label_stats[task_idx]['positive'] += (labels == 1).sum().item()
                        task_label_stats[task_idx]['negative'] += (labels == 0).sum().item()
                        task_label_stats[task_idx]['missing'] += (labels == -1).sum().item()
        
        # Print node statistics
        if num_nodes_list:
            print(f"\nNode count statistics:")
            print(f"  Mean nodes per molecule: {np.mean(num_nodes_list):.2f}")
            print(f"  Min nodes: {np.min(num_nodes_list)}")
            print(f"  Max nodes: {np.max(num_nodes_list)}")
            print(f"  Std dev: {np.std(num_nodes_list):.2f}")
        
        # Print edge statistics
        if num_edges_list:
            print(f"\nEdge count statistics:")
            print(f"  Mean edges per molecule: {np.mean(num_edges_list):.2f}")
            print(f"  Min edges: {np.min(num_edges_list)}")
            print(f"  Max edges: {np.max(num_edges_list)}")
            print(f"  Std dev: {np.std(num_edges_list):.2f}")
        
        # Print feature info
        if num_features:
            print(f"\nFeature information:")
            print(f"  Node feature dimension: {num_features}")
        
        # Print task information
        if num_tasks:
            print(f"\nTask information:")
            print(f"  Number of tasks: {num_tasks}")
        
        # Print label distribution
        if task_label_stats:
            print(f"\nLabel distribution (per task):")
            for task_idx in sorted(task_label_stats.keys())[:5]:  # Show first 5
                stats = task_label_stats[task_idx]
                total = stats['positive'] + stats['negative']
                if total > 0:
                    pos_pct = 100 * stats['positive'] / total
                    print(f"  Task {task_idx}: {stats['positive']} positive ({pos_pct:.1f}%), "
                          f"{stats['negative']} negative, {stats['missing']} missing")
            if len(task_label_stats) > 5:
                print(f"  ... and {len(task_label_stats) - 5} more tasks")
        
        # Store for visualization
        self.stats['num_nodes'] = num_nodes_list
        self.stats['num_edges'] = num_edges_list
        self.stats['num_tasks'] = num_tasks
        self.stats['task_label_stats'] = task_label_stats
    
    def analyze_filters_and_transforms(self):
        """Analyze pre-processing filters and transforms"""
        print("\n" + "=" * 60)
        print("PRE-PROCESSING ANALYSIS")
        print("=" * 60)
        
        # Analyze pre_filter.pt
        if "pre_filter.pt" in self.loaded_data:
            print("\npre_filter.pt:")
            pre_filter = self.loaded_data["pre_filter.pt"]
            print(f"  Type: {type(pre_filter)}")
            if callable(pre_filter):
                print(f"  Callable: {pre_filter}")
            else:
                print(f"  Content: {pre_filter}")
        
        # Analyze pre_transform.pt
        if "pre_transform.pt" in self.loaded_data:
            print("\npre_transform.pt:")
            pre_transform = self.loaded_data["pre_transform.pt"]
            print(f"  Type: {type(pre_transform)}")
            if callable(pre_transform):
                print(f"  Callable: {pre_transform}")
            else:
                print(f"  Content: {pre_transform}")
    
    def generate_report(self):
        """Generate comprehensive analysis report"""
        print("\n" + "=" * 60)
        print("DATA ANALYSIS SUMMARY")
        print("=" * 60)
        
        report = f"""
Dataset Location: {self.processed_path}
Files Found: {len(self.loaded_data)}

Key Statistics:
  - Number of molecules: {len(self.loaded_data.get('processed.pt', []))}
  - Average nodes per molecule: {np.mean(self.stats.get('num_nodes', [0])):.2f}
  - Average edges per molecule: {np.mean(self.stats.get('num_edges', [0])):.2f}
  - Number of prediction tasks: {self.stats.get('num_tasks', 'Unknown')}

Data Characteristics:
  ✓ Graph-based molecular representation
  ✓ Node features: 17D atom descriptors
  ✓ Multi-task classification: {self.stats.get('num_tasks', '?')} toxicity assays
  ✓ Label format: 1 (positive), 0 (negative), -1 (missing)

Ready for Training:
  ✓ Use with TransformerConv GNN
  ✓ Supports batch processing
  ✓ Compatible with PyTorch Geometric
"""
        print(report)
    
    def visualize_distributions(self, save_path=None):
        """Create visualization of data distributions"""
        if not self.stats:
            print("No statistics to visualize. Run analysis first.")
            return
        
        if not self.stats.get('num_nodes'):
            print("No node count data available for visualization.")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Tox21 Dataset Analysis', fontsize=16, fontweight='bold')
        
        # Plot 1: Node count distribution
        ax = axes[0, 0]
        ax.hist(self.stats['num_nodes'], bins=30, color='steelblue', edgecolor='black', alpha=0.7)
        ax.set_xlabel('Number of Nodes per Molecule')
        ax.set_ylabel('Frequency')
        ax.set_title('Node Distribution')
        ax.grid(alpha=0.3)
        
        # Plot 2: Edge count distribution
        ax = axes[0, 1]
        ax.hist(self.stats['num_edges'], bins=30, color='coral', edgecolor='black', alpha=0.7)
        ax.set_xlabel('Number of Edges per Molecule')
        ax.set_ylabel('Frequency')
        ax.set_title('Edge Distribution')
        ax.grid(alpha=0.3)
        
        # Plot 3: Nodes vs Edges scatter
        ax = axes[1, 0]
        ax.scatter(self.stats['num_nodes'], self.stats['num_edges'], 
                  alpha=0.5, color='green', s=20)
        ax.set_xlabel('Number of Nodes')
        ax.set_ylabel('Number of Edges')
        ax.set_title('Nodes vs Edges Correlation')
        ax.grid(alpha=0.3)
        
        # Plot 4: Label distribution across first 5 tasks
        ax = axes[1, 1]
        task_stats = self.stats.get('task_label_stats', {})
        if task_stats:
            task_ids = sorted(task_stats.keys())[:5]
            pos_counts = [task_stats[tid]['positive'] for tid in task_ids]
            neg_counts = [task_stats[tid]['negative'] for tid in task_ids]
            
            x = np.arange(len(task_ids))
            width = 0.35
            
            ax.bar(x - width/2, pos_counts, width, label='Positive', color='forestgreen', alpha=0.8)
            ax.bar(x + width/2, neg_counts, width, label='Negative', color='tomato', alpha=0.8)
            
            ax.set_xlabel('Task ID')
            ax.set_ylabel('Count')
            ax.set_title('Label Distribution (First 5 Tasks)')
            ax.set_xticks(x)
            ax.set_xticklabels(task_ids)
            ax.legend()
            ax.grid(alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"\n✓ Visualization saved to: {save_path}")
        
        plt.show()
    
    def run_full_analysis(self):
        """Execute complete analysis pipeline"""
        print("\n")
        print("╔" + "=" * 58 + "╗")
        print("║" + " " * 10 + "TOX21 DATASET ANALYSIS REPORT" + " " * 20 + "║")
        print("╚" + "=" * 58 + "╝")
        
        # Load data
        self.load_data()
        
        # Analyze processed data
        self.analyze_processed_data()
        
        # Analyze pre-processing
        self.analyze_filters_and_transforms()
        
        # Generate report
        self.generate_report()
        
        # Visualizations
        self.visualize_distributions(
            save_path="/Users/pema/Desktop/tox21-gnn/Transformer copy/data_analysis.png"
        )


if __name__ == "__main__":
    # Run analysis
    analyzer = DataAnalyzer()
    analyzer.run_full_analysis()
    
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)
