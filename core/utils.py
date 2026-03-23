"""
Utility functions shared across the codebase.
Covers tensor/numpy conversions, I/O, math helpers, and graph helpers.
"""

import os
import sys
import pickle
import warnings

import numpy as np
import torch
import networkx as nx

try:
    from sknetwork.ranking import PageRank
except ImportError:
    warnings.warn("scikit-network not installed — PageRank unavailable.")

from skimage.segmentation import slic


# ─── Tensor / numpy helpers ────────────────────────────────────────────────────

def tensor2numpy(x):
    if isinstance(x, torch.Tensor):
        return x.cpu().detach().numpy()
    return x

def numpy2cuda(array):
    tensor = torch.from_numpy(np.array(array))
    return tensor2cuda(tensor)

def tensor2cuda(tensor):
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    return tensor

def list2cuda(lst):
    return numpy2cuda(np.array(lst))


# ─── I/O helpers ───────────────────────────────────────────────────────────────

def save_dict(d, path):
    with open(path, "wb") as f:
        pickle.dump(d, f, protocol=pickle.HIGHEST_PROTOCOL)

def load_dict(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def make_dir(path):
    os.makedirs(path, exist_ok=True)

def load_model(path):
    """Load a PyTorch model, appending its directory to sys.path first."""
    sys.path.append(os.path.dirname(os.path.abspath(path)))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.load(path, map_location=device, weights_only=False)


# ─── Math helpers ──────────────────────────────────────────────────────────────

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def relu(x):
    return x * (x > 0)

def softplus(x):
    return np.log(1.0 + np.exp(x))

# ─── Superpixel helpers ────────────────────────────────────────────────────────

def superpixel_to_mask(x_superpixel, x_orig, segment_mask=None):
    """
    Convert a superpixel binary indicator matrix into a pixel-level mask.

    Args:
        x_superpixel: (n, num_superpixels) float tensor — 1 = superpixel present.
        x_orig:       (1, C, H, W) image tensor.
        segment_mask: cached output from a previous call (saves recomputing SLIC).

    Returns:
        mask_out:     (n, C, H, W) float tensor.
        segment_mask: (1, num_superpixels, H*W) tensor for caching.
    """
    x_superpixel = tensor2cuda(x_superpixel).float()
    _, C, H, W = x_orig.shape
    num_segments = x_superpixel.shape[1]

    if segment_mask is None:
        image = x_orig[0].permute(1, 2, 0).cpu()   # H x W x C
        segments = slic(image, n_segments=num_segments, sigma=5, start_label=0)
        pieces = [torch.tensor(segments == i, dtype=torch.float32).unsqueeze(0) for i in range(num_segments)]
        segment_mask = tensor2cuda(torch.cat(pieces, dim=0))  # num_sp x H x W
        segment_mask = segment_mask.unsqueeze(0).expand(x_superpixel.shape[0], -1, -1, -1)  # n x num_sp x H x W
        segment_mask = torch.flatten(segment_mask, 2)         # n x num_sp x (H*W)

    mask_out = torch.matmul(x_superpixel.unsqueeze(1), segment_mask).squeeze(1)  # n x (H*W)
    mask_out = mask_out.reshape(x_superpixel.shape[0], H, W).unsqueeze(1).expand(-1, C, -1, -1)
    return mask_out, segment_mask


# ─── G-graph helpers ───────────────────────────────────────────────────────────

def g_to_h(g_matrix, zero_threshold):
    """
    Convert the weighted directed explanation graph G to the binary redundancy
    graph H.  An edge (i→j) in H means j is directionally redundant given i.

    H[i, j] = 1  iff  |G[i, j]| <= zero_threshold  (and i ≠ j)
    """
    H = (np.abs(g_matrix) <= zero_threshold).astype(int)
    np.fill_diagonal(H, 0)
    return H


def _pagerank_fit(pagerank, adj, seeds=None):
    """
    Compatibility wrapper for scikit-network's PageRank.
    """
    # Convert to dense numpy array to avoid scipy sparse format incompatibilities
    # between different NetworkX / scikit-network version combinations.
    if hasattr(adj, 'toarray'):
        adj = adj.toarray()

    if hasattr(pagerank, 'fit_transform'):
        # old API (scikit-network < 0.32)
        if seeds is None:
            return pagerank.fit_transform(adj)
        else:
            return pagerank.fit_transform(adj, seeds=seeds)
    else:
        # new API (scikit-network >= 0.32)
        if seeds is None:
            pagerank.fit(adj)
        else:
            pagerank.fit(adj)
        return pagerank.scores_


def pagerank_scores(adj_matrix, shapley_values=None, damping=0.85):
    """
    Run PageRank on a weighted adjacency matrix.

    Args:
        adj_matrix:     (d, d) numpy array.
        shapley_values: optional (d,) personalisation weights.
        damping:        PageRank damping factor (default 0.85).

    Returns:
        node_groups:  list of np arrays, one per weakly-connected component.
        score_groups: list of score vectors, one per component.
    """
    pagerank = PageRank(damping_factor=damping)
    G = nx.from_numpy_array(adj_matrix, create_using=nx.DiGraph)

    components = list(nx.weakly_connected_components(G))
    subgraphs = [G.subgraph(c).copy() for c in components]

    node_groups, score_groups = [], []
    for nodes, sg in zip(components, subgraphs):
        adj = nx.adjacency_matrix(sg)
        scores = _pagerank_fit(pagerank, adj, seeds=shapley_values)
        node_groups.append(np.array(list(nodes)))
        score_groups.append(scores)

    return node_groups, score_groups


def find_mutual_redundancy(h_matrix):
    """
    Find groups of mutually redundant features (strongly connected components
    of size > 1 in the H graph).

    Returns a list of numpy int arrays, one per MR group.
    """
    H = nx.from_numpy_array(h_matrix, create_using=nx.DiGraph)
    components = nx.strongly_connected_components(H)
    return [np.array(list(c), dtype=int) for c in components if len(c) > 1]


def find_directional_redundancy(h_matrix):
    """
    Find source nodes (most influential) and sink nodes (directionally redundant)
    by applying PageRank to the condensation graph of each weakly connected
    component of H.

    Returns:
        source_nodes: list[np.ndarray]  — H-source node indices per component.
        sink_nodes:   list[np.ndarray]  — H-sink  node indices per component.
    """
    pagerank = PageRank()
    G = nx.from_numpy_array(h_matrix, create_using=nx.DiGraph)
    components = list(nx.strongly_connected_components(G))
    condensation = nx.condensation(G, components)

    source_nodes, sink_nodes = [], []
    node_mapping = np.array([condensation.graph["mapping"][i] for i in range(len(h_matrix))])

    for weak_nodes in nx.weakly_connected_components(condensation):
        subgraph = condensation.subgraph(weak_nodes).copy()
        adj = nx.adjacency_matrix(subgraph)
        if adj.todense().shape == (1, 1):
            continue
        scores = _pagerank_fit(pagerank, adj)
        weak_list = np.array(list(weak_nodes))

        # Sources = min PageRank
        src_idx = np.where(scores == scores.min())[0]
        src_condensed = weak_list[src_idx]
        src_nodes = np.concatenate([np.where(node_mapping == c)[0] for c in src_condensed])
        source_nodes.append(src_nodes)

        # Sinks = max PageRank (only if there is more than one unique score)
        if len(np.unique(scores)) > 1:
            snk_idx = np.where(scores == scores.max())[0]
            snk_condensed = weak_list[snk_idx]
            snk_nodes = np.concatenate([np.where(node_mapping == c)[0] for c in snk_condensed])
            sink_nodes.append(snk_nodes)

    return source_nodes, sink_nodes


def compute_pagerank_ranking(g_matrix, shapley_values=None, abs_method="softplus", damping=0.85):
    """
    Produce a feature importance ranking from the G-graph using PageRank.

    Args:
        g_matrix:       (d, d) weighted adjacency matrix.
        shapley_values: optional (d,) array for personalised PageRank.
        abs_method:     preprocessing applied to G before PageRank.
                        One of: 'softplus' | 'sigmoid' | 'relu' | 'abs' | 'none'.
        damping:        PageRank damping factor.

    Returns:
        scores: (d,) feature importance scores (higher = more important).
    """
    A = g_matrix.copy() + 1e-70  # ensure full connectivity

    transform = {"softplus": softplus, "sigmoid": sigmoid, "relu": relu,
                 "abs": np.abs, "none": lambda x: x}
    A = transform[abs_method](A)

    if shapley_values is not None:
        sv = shapley_values.copy()
        sv_min = sv.min()
        if sv_min < 0:
            sv = sv - sv_min          # shift entire vector so minimum is exactly 0
        sv = sv + 1e-70               # ensure no exact zeros so PageRank can normalize
    else:
        sv = None

    # Return scores for the largest (first) component; others get zero
    scores = np.zeros(g_matrix.shape[0])
    node_groups, score_groups = pagerank_scores(A, shapley_values=sv, damping=damping)
    for nodes, sc in zip(node_groups, score_groups):
        scores[nodes] = sc
    return scores


# ─── Image normalisation helper ────────────────────────────────────────────────

from torchvision import transforms

class UnNormalize(transforms.Normalize):
    """Reverse a torchvision Normalize transform."""
    def __init__(self, mean, std):
        std_inv = 1.0 / std
        mean_inv = -mean * std_inv
        super().__init__(mean=mean_inv, std=std_inv)

    def __call__(self, x):
        out = x.clone()
        for i in range(out.shape[0]):
            out[i] = super().__call__(out[i])
        return out