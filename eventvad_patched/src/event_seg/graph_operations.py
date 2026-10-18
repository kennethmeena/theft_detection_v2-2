"""
graph_propagation - RE-IMPLEMENTATION (not in the public EventVAD release).

The released repository imports `graph_propagation` from this module, but
the module it ships is a verbatim copy of video_processing.py and the
function does not exist anywhere, so Stage 1 cannot run as released (it
also causes a circular import). This file is our reconstruction from the
paper's description of graph-attention propagation over the dynamic
spatio-temporal graph with an orthogonal constraint, using the
hyper-parameters already present in the released config.py
(ortho_dim = 64, gat_iters = 1).

Algorithm (per iteration):
    Q   = fixed random orthogonal projection R^d -> R^64 (seed 42; the same
          seeded-QR construction the release uses for the flow projection)
    H   = row-normalise(X Q)
    a_ij = softmax_j( <H_i, H_j> / sqrt(64) + log w_ij ), over graph neighbours j
    X  <- 0.5 * X + 0.5 * sum_j a_ij X_j            (residual mix)
Isolated nodes keep their features.

It also FIXES a node-ordering bug: build_dynamic_graph() creates nodes
through add_edge() before add_node(i), so `G.nodes` is in edge-insertion
order rather than frame order, while detect_boundaries() differences
consecutive entries of G.nodes as if they were consecutive frames. We
return a graph whose nodes are inserted in frame order 0..n-1.

ANY RESULT PRODUCED WITH THIS FILE MUST BE REPORTED AS A RE-IMPLEMENTATION
OF EVENTVAD, NOT AS THE AUTHORS' CODE.
"""
import numpy as np
import networkx as nx
from scipy import sparse

from config import Config


def _ortho(d, k, seed=42):
    rng = np.random.RandomState(seed)
    q, _ = np.linalg.qr(rng.randn(max(d, k), max(d, k)))
    return q[:d, :k].astype(np.float32)


def graph_propagation(G):
    n = G.number_of_nodes()
    if n == 0:
        return G
    X = np.stack([np.asarray(G.nodes[i]['feature'], dtype=np.float32) for i in range(n)])
    edges = np.array([(u, v, w) for u, v, w in G.edges(data='weight', default=1.0)],
                     dtype=np.float64).reshape(-1, 3)
    if len(edges):
        src = np.concatenate([edges[:, 0], edges[:, 1]]).astype(np.int64)
        dst = np.concatenate([edges[:, 1], edges[:, 0]]).astype(np.int64)
        w = np.concatenate([edges[:, 2], edges[:, 2]])
        Q = _ortho(X.shape[1], Config.ortho_dim)
        for _ in range(max(1, Config.gat_iters)):
            H = X @ Q
            H /= (np.linalg.norm(H, axis=1, keepdims=True) + 1e-6)
            logits = np.einsum('ij,ij->i', H[src], H[dst]) / np.sqrt(Config.ortho_dim)
            logits += np.log(np.clip(w, 1e-8, None))
            order = np.argsort(src, kind='stable')
            s_sorted, l_sorted = src[order], logits[order]
            starts = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1]])
            mx = np.maximum.reduceat(l_sorted, starts)
            counts = np.diff(np.r_[starts, len(s_sorted)])
            e = np.exp(l_sorted - np.repeat(mx, counts))
            denom = np.add.reduceat(e, starts)
            a = e / np.repeat(denom, counts)
            A = sparse.csr_matrix((a, (s_sorted, dst[order])), shape=(n, n))
            agg = A @ X
            has_nb = np.asarray(A.sum(axis=1)).ravel() > 0
            X = np.where(has_nb[:, None], 0.5 * X + 0.5 * agg, X).astype(np.float32)
    # rebuild in frame order (fixes the node-ordering bug, see docstring)
    G2 = nx.Graph()
    for i in range(n):
        G2.add_node(i, feature=X[i])
    G2.add_edges_from(G.edges(data=True))
    return G2
