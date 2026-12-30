import os
import time
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data

try:
    from TransformerConv.transformer_gnn import MultiTaskTransformerGNN
except ImportError:
    from transformer_gnn import MultiTaskTransformerGNN


def load_graphs(split_name, dir_path="data/tox21/graphs"):
    path = os.path.join(dir_path, f"{split_name}_graphs.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Graph file not found: {path}")
    graphs = torch.load(path, weights_only=False)
    print(f"Loaded {len(graphs)} graphs from {path}")
    return graphs


def _prepare_targets(logits, targets):
    # Ensure targets have shape [batch_size, num_tasks] to match logits
    if targets is None:
        return None
    if targets.dim() == 1:
        # Many PyG batches concatenate 1D graph-level labels; reshape if possible
        if targets.numel() == logits.numel():
            targets = targets.view_as(logits)
        else:
            # Try to infer num_tasks
            num_tasks = logits.size(1)
            if targets.numel() % num_tasks == 0:
                targets = targets.view(-1, num_tasks)
    return targets


def masked_bce_loss(logits, targets):
    # logits: [batch_size, num_tasks], targets: [batch_size, num_tasks]
    targets = _prepare_targets(logits, targets)
    if targets is None:
        return torch.tensor(0.0, device=logits.device)
    # Exclude NaN and sentinel (-1) or out-of-range labels from loss computation
    mask = (~torch.isnan(targets)) & (targets != -1) & torch.isfinite(targets)
    # Also restrict to valid probability range [0,1]
    mask = mask & (targets >= 0.0) & (targets <= 1.0)
    if mask.sum() == 0:
        return torch.tensor(0.0, device=logits.device)
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    loss = loss * mask
    # Use float sum / count to avoid integer division
    return loss.sum() / mask.sum().float()


def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            targets = batch.y
            loss = masked_bce_loss(logits, targets)
            total_loss += loss.item() * (1)
            total_count += 1
    return total_loss / (total_count if total_count>0 else 1)


# ---------------------------------------------------------------------------
# Sanitization & Diagnostics
# ---------------------------------------------------------------------------

def _safe_min_max(tensor):
    """Return (min, max, num_finite) for tensor while ignoring non-finite values."""
    if tensor is None:
        return None, None, 0
    fin = tensor[torch.isfinite(tensor)]
    if fin.numel() == 0:
        return None, None, 0
    return float(fin.min().item()), float(fin.max().item()), int(fin.numel())


def _sanitize_graph_inplace(graph):
    """Attempt to sanitize a single PyG Data graph in-place.

    - Replaces NaN/inf in `x` and `edge_attr` with zeros
    - Ensures `y` is float and replaces invalid labels with NaN

    Returns: (ok:bool, reason:str)
    """
    # Node features
    if hasattr(graph, 'x') and graph.x is not None:
        graph.x = graph.x.to(torch.float32)
        graph.x = torch.nan_to_num(graph.x, nan=0.0, posinf=0.0, neginf=0.0)
        if not torch.isfinite(graph.x).all():
            return False, 'x contains non-finite values after nan_to_num'

    # Edge attributes
    if hasattr(graph, 'edge_attr') and graph.edge_attr is not None:
        graph.edge_attr = graph.edge_attr.to(torch.float32)
        graph.edge_attr = torch.nan_to_num(graph.edge_attr, nan=0.0, posinf=0.0, neginf=0.0)
        if not torch.isfinite(graph.edge_attr).all():
            return False, 'edge_attr contains non-finite values after nan_to_num'

    # Labels
    if hasattr(graph, 'y') and graph.y is not None:
        graph.y = graph.y.to(torch.float32)
        # Keep sentinel -1 as missing, set to NaN
        if (graph.y == -1).any():
            graph.y = torch.where(graph.y == -1, torch.tensor(float('nan'), dtype=graph.y.dtype), graph.y)
        # Set labels outside [0,1] to NaN
        invalid_mask = (~torch.isfinite(graph.y)) | (graph.y < 0.0) | (graph.y > 1.0)
        if invalid_mask.any():
            graph.y = torch.where(invalid_mask, torch.tensor(float('nan'), dtype=graph.y.dtype), graph.y)

    return True, 'sanitized'


def scan_and_filter_graphs(graphs, model, device, max_check=None):
    """Scan graphs for issues and filter out problematic ones.

    For each graph:
    - Try to sanitize features/labels
    - Do a forward pass; if logits are non-finite, the graph is removed

    Returns: sanitized_graphs, removed_list (list of (idx, reason))
    """
    model.eval()
    sanitized = []
    removed = []

    for idx, g in enumerate(graphs):
        ok, reason = _sanitize_graph_inplace(g)
        if not ok:
            removed.append((idx, reason))
            continue

        # Forward pass test
        try:
            device_graph = g.to(device)
            with torch.no_grad():
                logits = model(device_graph)
            if not torch.isfinite(logits).all():
                removed.append((idx, 'logits non-finite'))
                continue
        except Exception as e:
            removed.append((idx, f'forward_exception:{e}'))
            continue

        sanitized.append(g)

        if max_check is not None and len(sanitized) >= max_check:
            # if limiting checks, keep scanning but skip forward testing for remaining
            for j in range(idx+1, len(graphs)):
                if j % 1000 == 0:
                    pass
            break

    print(f"Sanitization: kept {len(sanitized)} / {len(graphs)} graphs; removed {len(removed)}")
    if removed:
        print("Examples of removed graphs:", removed[:10])

    return sanitized, removed


# ---------------------------------------------------------------------------

def train(
    train_graphs,
    valid_graphs,
    test_graphs,
    epochs=50,
    batch_size=32,
    lr=1e-4,
    weight_decay=1e-5,
    patience=7,
    device=None,
    model_save_path="models/transformer_gnn_best.pt",
):
    device = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

    # Model (do not modify model code as requested)
    # Detect dims conservatively from a sample
    sample = train_graphs[0]
    num_node_features = sample.x.shape[1]
    num_tasks = sample.y.shape[0]
    use_rdkit = hasattr(sample, 'rdkit_features')
    print(f"Detected num_node_features={num_node_features}, num_tasks={num_tasks}, use_rdkit={use_rdkit}")

    model = MultiTaskTransformerGNN(
        num_node_features=num_node_features,
        num_tasks=num_tasks,
        use_rdkit=use_rdkit,
    ).to(device)

    # Sanitize and filter graphs (run quick forward checks)
    print("Scanning and sanitizing training graphs...")
    train_graphs, removed_train = scan_and_filter_graphs(train_graphs, model, device)
    print("Scanning and sanitizing validation graphs...")
    valid_graphs, removed_valid = scan_and_filter_graphs(valid_graphs, model, device)
    print("Scanning and sanitizing test graphs...")
    test_graphs, removed_test = scan_and_filter_graphs(test_graphs, model, device)

    # Data loaders (after sanitization)
    train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_graphs, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_graphs, batch_size=batch_size, shuffle=False)

    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Model (do not modify model code as requested)
    model = MultiTaskTransformerGNN(
        num_node_features=num_node_features,
        num_tasks=num_tasks,
        use_rdkit=use_rdkit,
    ).to(device)

    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_loss = float('inf')
    best_epoch = -1

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        batches = 0
        t0 = time.time()
        for batch_idx, batch in enumerate(train_loader):
            batch = batch.to(device)
            optimizer.zero_grad()
            logits = model(batch)
            targets = batch.y
            # Ensure targets shape matches logits (handle PyG concatenation)
            loss = masked_bce_loss(logits, targets)

            # Defensive: skip batch if loss is NaN or not finite
            if not torch.isfinite(loss):
                print(f"  ⚠ Skipping batch {batch_idx} due to non-finite loss: {loss}")
                # Log diagnostic for first occurrence
                try:
                    t = _prepare_targets(logits, targets)
                    mask = (~torch.isnan(t)) & (t != -1) & torch.isfinite(t) & (t >= 0.0) & (t <= 1.0)
                    print(f"    mask.sum={mask.sum().item()}, mask.numel={mask.numel()}")
                    print(f"    logits stats: min={logits.min().item():.4f}, max={logits.max().item():.4f}")
                    if t is not None:
                        tmin, tmax, tcount = _safe_min_max(t)
                    if tcount > 0:
                        print(f"    targets stats: min={tmin:.4f}, max={tmax:.4f}, finite_count={tcount}")
                    else:
                        print("    targets stats: no finite values")
                except Exception as e:
                    print(f"    Diagnostic error: {e}")
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            batches += 1

        avg_train_loss = epoch_loss / (batches if batches>0 else 1)
        val_loss = evaluate(model, valid_loader, device)
        t_elapsed = time.time() - t0

        print(f"Epoch {epoch:03d} | Train loss: {avg_train_loss:.4f} | Val loss: {val_loss:.4f} | Time: {t_elapsed:.1f}s")

        # Checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), model_save_path)
            print(f"  ✨ New best model saved (epoch {epoch}) with val_loss={val_loss:.4f}")

        # Early stopping
        if epoch - best_epoch >= patience:
            print(f"Stopping early at epoch {epoch}. Best epoch was {best_epoch}.")
            break

# Ensure at least a checkpoint exists
    if best_epoch == -1:
        print("No checkpoint saved during training (validation loss was nan); saving final model state.")
        torch.save(model.state_dict(), model_save_path)
        best_epoch = 'final'

    # Load best model
    model.load_state_dict(torch.load(model_save_path, map_location=device))
    test_loss = evaluate(model, test_loader, device)
    print(f"Test loss (best model from epoch {best_epoch}): {test_loss:.4f}")

    # Optionally compute simple accuracy per-task where labels exist
    print("Training complete.")

    return model


if __name__ == "__main__":
    # Load graphs
    train_graphs = load_graphs('train')
    valid_graphs = load_graphs('valid')
    test_graphs = load_graphs('test')

    # Train
    model = train(train_graphs, valid_graphs, test_graphs, epochs=100, batch_size=64)
    print("Model training finished and saved.")
