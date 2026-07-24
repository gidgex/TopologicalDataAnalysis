"""
Financial Network TDA Example
===============================

Applies topological data analysis to synthetic interbank lending networks.
Demonstrates how persistent homology and motif-based analysis can detect
systemic risk indicators and "crisis motifs" in time-varying financial
networks.

The analysis draws on ideas from Causal Motif Theory (CMT):
  - Directed motifs in the lending DAG capture recurrent interaction patterns.
  - Time-varying Betti numbers track the formation/collapse of cyclical
    lending structures.
  - Sudden jumps in beta_1 (loops) signal emerging risk concentration.

Dependencies: numpy, networkx, matplotlib, tda_toolkit (local)
"""

from __future__ import annotations

import sys
import os
from typing import Dict, List, Tuple

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tda_toolkit import (
    compute_persistence,
    PersistenceDiagram,
    plot_persistence_diagram,
    bottleneck_distance,
)

# ---------------------------------------------------------------------------
# Synthetic network generators
# ---------------------------------------------------------------------------

def generate_interbank_network(n_banks: int = 20,
                               edge_prob: float = 0.15,
                               seed: int = 0) -> nx.DiGraph:
    """Generate a random directed Erdos-Renyi interbank lending network.

    Each edge (i -> j) means bank i has lent to bank j.  Edge weights
    represent exposure amounts.

    Parameters
    ----------
    n_banks : int
        Number of banks.
    edge_prob : float
        Probability of a directed edge between any ordered pair.
    seed : int
        Random seed.

    Returns
    -------
    nx.DiGraph
    """
    rng = np.random.default_rng(seed)
    G = nx.DiGraph()
    G.add_nodes_from(range(n_banks))
    for i in range(n_banks):
        for j in range(n_banks):
            if i != j and rng.random() < edge_prob:
                weight = rng.exponential(scale=50.0)
                G.add_edge(i, j, weight=round(weight, 2))
    return G


def generate_crisis_network(n_banks: int = 20, seed: int = 0) -> nx.DiGraph:
    """Generate a network with concentrated lending cycles (crisis topology).

    A "too-interconnected-to-fail" pattern: a dense core of 5 banks with
    heavy bilateral lending, surrounded by peripheral banks.
    """
    rng = np.random.default_rng(seed)
    G = nx.DiGraph()
    G.add_nodes_from(range(n_banks))
    core = list(range(5))

    # Dense core with cycles
    for i in core:
        for j in core:
            if i != j:
                G.add_edge(i, j, weight=round(rng.exponential(200.0), 2))

    # Peripheral connections
    for i in range(5, n_banks):
        # Each peripheral bank connects to 1-3 core banks
        targets = rng.choice(core, size=rng.integers(1, 4), replace=False)
        for t in targets:
            G.add_edge(i, t, weight=round(rng.exponential(30.0), 2))
            if rng.random() < 0.3:
                G.add_edge(t, i, weight=round(rng.exponential(20.0), 2))

    return G


# ---------------------------------------------------------------------------
# Network -> point cloud embedding for TDA
# ---------------------------------------------------------------------------

def network_to_point_cloud(G: nx.DiGraph,
                           method: str = "spectral") -> np.ndarray:
    """Embed a directed graph into R^2 for topological analysis.

    Parameters
    ----------
    G : nx.DiGraph
    method : str
        "spectral" uses the eigenvectors of the symmetrized Laplacian.

    Returns
    -------
    ndarray, shape (n, 2)
    """
    n = G.number_of_nodes()
    if n < 3:
        return np.zeros((n, 2))

    # Symmetrize the adjacency
    A = nx.to_numpy_array(G) + nx.to_numpy_array(G).T
    D = np.diag(A.sum(axis=1))
    L = D - A

    # Compute Fiedler-like embedding
    eigvals, eigvecs = np.linalg.eigh(L)
    # Use 2nd and 3rd smallest eigenvalues
    idx = np.argsort(eigvals)
    coords = eigvecs[:, idx[1:3]]

    # Normalize to [0,1]
    for col in range(2):
        mn, mx = coords[:, col].min(), coords[:, col].max()
        if mx - mn > 1e-10:
            coords[:, col] = (coords[:, col] - mn) / (mx - mn)

    return coords


# ---------------------------------------------------------------------------
# Motif detection (CMT-inspired)
# ---------------------------------------------------------------------------

CRISIS_MOTIFS = {
    "bilateral_cycle": "A->B, B->A  (mutual exposure)",
    "triangle_cycle":  "A->B->C->A  (triangular lending cycle)",
    "fan_in":          "B->A, C->A, D->A  (concentration of funding)",
    "fan_out":         "A->B, A->C, A->D  (concentration of exposure)",
}


def count_bilateral_cycles(G: nx.DiGraph) -> int:
    """Count pairs (i,j) with both i->j and j->i edges."""
    count = 0
    for u, v in G.edges():
        if G.has_edge(v, u) and u < v:
            count += 1
    return count


def count_triangle_cycles(G: nx.DiGraph) -> int:
    """Count directed 3-cycles: i->j->k->i."""
    count = 0
    nodes = list(G.nodes())
    for i in nodes:
        for j in G.successors(i):
            for k in G.successors(j):
                if k != i and G.has_edge(k, i):
                    count += 1
    return count // 3  # Each triangle counted 3 times


def count_fan_in(G: nx.DiGraph, threshold: int = 3) -> int:
    """Count nodes with in-degree >= threshold (funding concentration)."""
    return sum(1 for n in G.nodes() if G.in_degree(n) >= threshold)


def count_fan_out(G: nx.DiGraph, threshold: int = 3) -> int:
    """Count nodes with out-degree >= threshold (exposure concentration)."""
    return sum(1 for n in G.nodes() if G.out_degree(n) >= threshold)


def motif_report(G: nx.DiGraph) -> Dict[str, int]:
    """Count all crisis motifs in the network.

    Returns
    -------
    dict
        Motif name -> count.
    """
    return {
        "bilateral_cycles": count_bilateral_cycles(G),
        "triangle_cycles": count_triangle_cycles(G),
        "fan_in_nodes": count_fan_in(G),
        "fan_out_nodes": count_fan_out(G),
    }


# ---------------------------------------------------------------------------
# Time-varying analysis
# ---------------------------------------------------------------------------

def evolve_network(G_base: nx.DiGraph, n_steps: int = 20,
                   crisis_onset: int = 10, seed: int = 0
                   ) -> List[nx.DiGraph]:
    """Simulate a time series of interbank networks.

    Before *crisis_onset*, edges are randomly rewired (stable regime).
    After *crisis_onset*, core banks form increasingly dense bilateral
    connections (crisis regime).

    Parameters
    ----------
    G_base : nx.DiGraph
        Starting network.
    n_steps : int
        Number of time steps.
    crisis_onset : int
        Step at which crisis dynamics begin.
    seed : int

    Returns
    -------
    list of nx.DiGraph
    """
    rng = np.random.default_rng(seed)
    snapshots: List[nx.DiGraph] = []
    G = G_base.copy()
    nodes = list(G.nodes())
    n = len(nodes)

    for t in range(n_steps):
        G_t = G.copy()

        if t < crisis_onset:
            # Stable regime: random small perturbations
            for _ in range(3):
                u, v = rng.choice(nodes, 2, replace=False)
                if G_t.has_edge(u, v):
                    G_t.remove_edge(u, v)
                else:
                    G_t.add_edge(u, v, weight=round(rng.exponential(50.0), 2))
        else:
            # Crisis regime: add bilateral edges among core banks
            intensity = (t - crisis_onset + 1) / (n_steps - crisis_onset)
            core_size = min(n, max(3, int(5 + intensity * 5)))
            core = nodes[:core_size]
            for i in core:
                for j in core:
                    if i != j and rng.random() < 0.3 * intensity:
                        w = round(rng.exponential(100.0 * intensity + 50), 2)
                        G_t.add_edge(i, j, weight=w)

        snapshots.append(G_t)
        G = G_t

    return snapshots


def compute_time_series_topology(snapshots: List[nx.DiGraph],
                                 max_radius: float = 1.5
                                 ) -> Dict[str, np.ndarray]:
    """Compute topological summaries for each network snapshot.

    Returns
    -------
    dict with keys:
        "beta_0" : ndarray of max beta_0 values
        "beta_1" : ndarray of max beta_1 values
        "bilateral" : ndarray of bilateral cycle counts
        "triangles" : ndarray of triangle cycle counts
        "fan_in" : ndarray of fan-in node counts
        "fan_out" : ndarray of fan-out node counts
        "persistence_max_h1" : ndarray of max H1 persistence
    """
    T = len(snapshots)
    results = {
        "beta_0": np.zeros(T),
        "beta_1": np.zeros(T),
        "bilateral": np.zeros(T),
        "triangles": np.zeros(T),
        "fan_in": np.zeros(T),
        "fan_out": np.zeros(T),
        "persistence_max_h1": np.zeros(T),
    }

    eps_grid = np.linspace(0.0, max_radius, 50)

    for t, G in enumerate(snapshots):
        pts = network_to_point_cloud(G)
        dgm = compute_persistence(pts, max_dim=2, max_radius=max_radius)

        results["beta_0"][t] = max(dgm.betti(e, 0) for e in eps_grid)
        results["beta_1"][t] = max(dgm.betti(e, 1) for e in eps_grid)

        h1 = dgm.by_dimension(1)
        results["persistence_max_h1"][t] = max(
            (p.persistence for p in h1 if np.isfinite(p.death)), default=0.0)

        motifs = motif_report(G)
        results["bilateral"][t] = motifs["bilateral_cycles"]
        results["triangles"][t] = motifs["triangle_cycles"]
        results["fan_in"][t] = motifs["fan_in_nodes"]
        results["fan_out"][t] = motifs["fan_out_nodes"]

    return results


# ---------------------------------------------------------------------------
# Systemic risk indicator
# ---------------------------------------------------------------------------

def systemic_risk_score(results: Dict[str, np.ndarray]) -> np.ndarray:
    """Composite systemic risk indicator combining topological and motif data.

    Risk = 0.3 * normalized(max_beta_1) + 0.2 * normalized(bilateral)
         + 0.2 * normalized(triangles) + 0.15 * normalized(fan_in)
         + 0.15 * normalized(fan_out)
    """
    def _norm(x: np.ndarray) -> np.ndarray:
        mx = x.max()
        return x / mx if mx > 0 else x

    score = (0.3 * _norm(results["beta_1"])
             + 0.2 * _norm(results["bilateral"])
             + 0.2 * _norm(results["triangles"])
             + 0.15 * _norm(results["fan_in"])
             + 0.15 * _norm(results["fan_out"]))
    return score


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("Financial Network TDA Example")
    print("=" * 60)

    # --- Static comparison --------------------------------------------------
    print("\n--- Static Network Comparison ---")

    G_normal = generate_interbank_network(20, edge_prob=0.12, seed=42)
    G_crisis = generate_crisis_network(20, seed=42)

    for label, G in [("Normal", G_normal), ("Crisis", G_crisis)]:
        print(f"\n{label} network:")
        print(f"  Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
        motifs = motif_report(G)
        for k, v in motifs.items():
            print(f"  {k:20s}: {v}")

        pts = network_to_point_cloud(G)
        dgm = compute_persistence(pts, max_dim=2, max_radius=1.5)
        h1 = dgm.by_dimension(1)
        max_h1 = max((p.persistence for p in h1 if np.isfinite(p.death)),
                     default=0.0)
        print(f"  H0 pairs: {len(dgm.by_dimension(0))}")
        print(f"  H1 pairs: {len(h1)}")
        print(f"  Max H1 persistence: {max_h1:.4f}")

    # Bottleneck distance between the two embeddings
    pts_n = network_to_point_cloud(G_normal)
    pts_c = network_to_point_cloud(G_crisis)
    dgm_n = compute_persistence(pts_n, max_dim=2, max_radius=1.5)
    dgm_c = compute_persistence(pts_c, max_dim=2, max_radius=1.5)
    bd = bottleneck_distance(dgm_n, dgm_c, dim=1)
    print(f"\nBottleneck distance (H1) between Normal and Crisis: {bd:.4f}")

    # --- Time-varying analysis ----------------------------------------------
    print("\n--- Time-Varying Analysis ---")
    print("Simulating 20 time steps (crisis onset at t=10)...")

    G_base = generate_interbank_network(20, edge_prob=0.12, seed=7)
    snapshots = evolve_network(G_base, n_steps=20, crisis_onset=10, seed=7)
    results = compute_time_series_topology(snapshots)
    risk = systemic_risk_score(results)

    print("\nTime  beta_0  beta_1  bilateral  triangles  risk_score")
    for t in range(len(snapshots)):
        print(f"  {t:2d}    {results['beta_0'][t]:4.0f}"
              f"    {results['beta_1'][t]:4.0f}"
              f"       {results['bilateral'][t]:4.0f}"
              f"       {results['triangles'][t]:4.0f}"
              f"      {risk[t]:.3f}")

    # --- Plotting -----------------------------------------------------------
    fig = plt.figure(figsize=(16, 14))

    # Row 1: Static comparison
    ax1 = fig.add_subplot(3, 3, 1)
    pos_n = {i: pts_n[i] for i in range(len(pts_n))}
    nx.draw_networkx(G_normal, pos=pos_n, ax=ax1, node_size=100,
                     font_size=6, arrows=True, arrowsize=8,
                     node_color="skyblue", edge_color="gray", width=0.5)
    ax1.set_title("Normal Network", fontsize=10)

    ax2 = fig.add_subplot(3, 3, 2)
    pos_c = {i: pts_c[i] for i in range(len(pts_c))}
    nx.draw_networkx(G_crisis, pos=pos_c, ax=ax2, node_size=100,
                     font_size=6, arrows=True, arrowsize=8,
                     node_color="salmon", edge_color="gray", width=0.5)
    ax2.set_title("Crisis Network", fontsize=10)

    ax3 = fig.add_subplot(3, 3, 3)
    plot_persistence_diagram(dgm_n, ax=ax3, show=False,
                             title="PD: Normal")
    plot_persistence_diagram(dgm_c, ax=ax3, show=False,
                             title="PD: Normal (blue/orange) vs Crisis")

    # Row 2: Time series
    time = np.arange(len(snapshots))

    ax4 = fig.add_subplot(3, 3, 4)
    ax4.plot(time, results["beta_0"], "b-o", markersize=4, label=r"$\beta_0$")
    ax4.plot(time, results["beta_1"], "r-s", markersize=4, label=r"$\beta_1$")
    ax4.axvline(x=10, color="gray", linestyle="--", alpha=0.5,
                label="Crisis onset")
    ax4.set_xlabel("Time step")
    ax4.set_ylabel("Max Betti number")
    ax4.set_title("Time-Varying Betti Numbers")
    ax4.legend(fontsize=8)

    ax5 = fig.add_subplot(3, 3, 5)
    ax5.plot(time, results["bilateral"], "g-o", markersize=4,
             label="Bilateral cycles")
    ax5.plot(time, results["triangles"], "m-s", markersize=4,
             label="Triangle cycles")
    ax5.axvline(x=10, color="gray", linestyle="--", alpha=0.5)
    ax5.set_xlabel("Time step")
    ax5.set_ylabel("Count")
    ax5.set_title("Crisis Motif Counts")
    ax5.legend(fontsize=8)

    ax6 = fig.add_subplot(3, 3, 6)
    ax6.plot(time, results["fan_in"], "c-o", markersize=4, label="Fan-in nodes")
    ax6.plot(time, results["fan_out"], "y-s", markersize=4, label="Fan-out nodes")
    ax6.axvline(x=10, color="gray", linestyle="--", alpha=0.5)
    ax6.set_xlabel("Time step")
    ax6.set_ylabel("Count")
    ax6.set_title("Concentration Motifs")
    ax6.legend(fontsize=8)

    # Row 3: Risk indicator and H1 persistence
    ax7 = fig.add_subplot(3, 3, 7)
    ax7.fill_between(time, 0, risk, alpha=0.3, color="red")
    ax7.plot(time, risk, "r-", linewidth=2)
    ax7.axvline(x=10, color="gray", linestyle="--", alpha=0.5,
                label="Crisis onset")
    ax7.axhline(y=0.5, color="orange", linestyle=":", alpha=0.7,
                label="Warning threshold")
    ax7.set_xlabel("Time step")
    ax7.set_ylabel("Risk score")
    ax7.set_title("Composite Systemic Risk Indicator")
    ax7.legend(fontsize=8)
    ax7.set_ylim(0, 1.1)

    ax8 = fig.add_subplot(3, 3, 8)
    ax8.plot(time, results["persistence_max_h1"], "k-o", markersize=4)
    ax8.axvline(x=10, color="gray", linestyle="--", alpha=0.5)
    ax8.set_xlabel("Time step")
    ax8.set_ylabel("Max H1 persistence")
    ax8.set_title("H1 Persistence Over Time")

    ax9 = fig.add_subplot(3, 3, 9)
    # Show network at t=0 vs t=19
    for t_show, color, label in [(0, "skyblue", "t=0 (stable)"),
                                  (19, "salmon", "t=19 (crisis)")]:
        G_show = snapshots[t_show]
        pts_show = network_to_point_cloud(G_show)
        pos_show = {i: pts_show[i] for i in range(len(pts_show))}
        nx.draw_networkx_nodes(G_show, pos=pos_show, ax=ax9, node_size=60,
                               node_color=color, label=label, alpha=0.7)
        nx.draw_networkx_edges(G_show, pos=pos_show, ax=ax9,
                               edge_color=color, alpha=0.3, width=0.5,
                               arrows=True, arrowsize=6)
    ax9.set_title("Network: t=0 vs t=19")
    ax9.legend(fontsize=8)

    plt.tight_layout()
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "financial_network_results.png")
    plt.savefig(out_path, dpi=150)
    print(f"\nFigure saved to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
