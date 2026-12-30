import torch
import os

def load_test_graphs():
    """
    Load the test graphs from the saved PyTorch Geometric dataset.

    Returns:
        List of PyTorch Geometric Data objects for the test set
    """
    file_path = "data/tox21/graphs/test_graphs.pt"

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Test graphs file not found at {file_path}")

    # Load the graphs (use weights_only=False for PyG Data objects)
    test_graphs = torch.load(file_path, weights_only=False)

    print(f"Loaded {len(test_graphs)} test graphs")
    if test_graphs:
        sample_graph = test_graphs[0]
        print(f"Sample graph: {sample_graph.num_nodes} nodes, {sample_graph.num_edges} edges")
        print(f"Node features shape: {sample_graph.x.shape}")
        print(f"Edge index shape: {sample_graph.edge_index.shape}")
        print(f"Labels shape: {sample_graph.y.shape}")

    return test_graphs

if __name__ == "__main__":
    # Example usage
    test_graphs = load_test_graphs()
    print(f"\nTotal test graphs loaded: {len(test_graphs)}")
    print(f"\nTotal test graphs loaded: {test_graphs[0]}")
