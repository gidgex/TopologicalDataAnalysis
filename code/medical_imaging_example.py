"""
Medical Imaging TDA Example
============================

Applies topological data analysis to synthetic 2D "tumor" point clouds.
Demonstrates how persistent homology can distinguish healthy tissue
(diffuse point patterns) from pathological tissue (ring-like or
clustered structures with non-trivial topology).

Dependencies: numpy, matplotlib, tda_toolkit (local)
"""

from __future__ import annotations

import sys
import os
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt

# Ensure the local package is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tda_toolkit import (
    compute_persistence,
    PersistenceDiagram,
    plot_persistence_diagram,
    plot_betti_curves,
    bottleneck_distance,
)


# ---------------------------------------------------------------------------
# Synthetic data generators
# ---------------------------------------------------------------------------

def generate_healthy_tissue(n: int = 60, seed: int = 0) -> np.ndarray:
    """Generate a diffuse uniform point cloud representing healthy tissue.

    Healthy tissue has no large-scale topological features: beta_0 drops
    quickly to 1, and beta_1 stays near 0.
    """
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 1, size=(n, 2))


def generate_tumor_ring(n: int = 60, radius: float = 0.3,
                        center: Tuple[float, float] = (0.5, 0.5),
                        noise: float = 0.04, seed: int = 0) -> np.ndarray:
    """Generate a ring-shaped point cloud mimicking a tumor boundary.

    Tumors with necrotic cores often present as annular structures in
    imaging.  This creates a persistent H1 feature (a loop).
    """
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0, 2 * np.pi, n)
    r = radius + rng.normal(0, noise, n)
    x = center[0] + r * np.cos(theta)
    y = center[1] + r * np.sin(theta)
    return np.column_stack([x, y])


def generate_multi_cluster(n_clusters: int = 3, pts_per: int = 20,
                           spread: float = 0.06, seed: int = 0) -> np.ndarray:
    """Generate multiple Gaussian clusters (e.g. metastatic foci).

    Multiple well-separated clusters create persistent H0 features
    (several connected components at intermediate scales).
    """
    rng = np.random.default_rng(seed)
    centers = rng.uniform(0.2, 0.8, size=(n_clusters, 2))
    pts = []
    for c in centers:
        pts.append(c + rng.normal(0, spread, size=(pts_per, 2)))
    return np.vstack(pts)


def generate_figure_eight(n: int = 80, radius: float = 0.2,
                          noise: float = 0.03, seed: int = 0) -> np.ndarray:
    """Generate a figure-eight shaped point cloud (two loops).

    This creates two persistent H1 features.
    """
    rng = np.random.default_rng(seed)
    half = n // 2
    theta1 = rng.uniform(0, 2 * np.pi, half)
    theta2 = rng.uniform(0, 2 * np.pi, n - half)
    r1 = radius + rng.normal(0, noise, half)
    r2 = radius + rng.normal(0, noise, n - half)
    x1 = 0.35 + r1 * np.cos(theta1)
    y1 = 0.5 + r1 * np.sin(theta1)
    x2 = 0.65 + r2 * np.cos(theta2)
    y2 = 0.5 + r2 * np.sin(theta2)
    return np.column_stack([
        np.concatenate([x1, x2]),
        np.concatenate([y1, y2]),
    ])


# ---------------------------------------------------------------------------
# Betti profile classifier
# ---------------------------------------------------------------------------

def betti_profile(dgm: PersistenceDiagram,
                  eps_values: np.ndarray) -> np.ndarray:
    """Compute a feature vector [beta_0(eps), beta_1(eps)] over a grid.

    Parameters
    ----------
    dgm : PersistenceDiagram
    eps_values : ndarray, shape (m,)

    Returns
    -------
    ndarray, shape (m, 2)
    """
    profile = np.zeros((len(eps_values), 2))
    for i, eps in enumerate(eps_values):
        profile[i, 0] = dgm.betti(eps, 0)
        profile[i, 1] = dgm.betti(eps, 1)
    return profile


def classify_sample(dgm: PersistenceDiagram, threshold_h1: float = 0.08
                    ) -> str:
    """Classify a sample as healthy or pathological based on H1 persistence.

    A sample is called pathological if it has at least one H1 feature with
    persistence above *threshold_h1*.

    Parameters
    ----------
    dgm : PersistenceDiagram
    threshold_h1 : float
        Minimum persistence for a significant loop.

    Returns
    -------
    str
        "healthy" or "pathological"
    """
    h1_pairs = dgm.by_dimension(1)
    max_pers = max((p.persistence for p in h1_pairs), default=0.0)
    return "pathological" if max_pers > threshold_h1 else "healthy"


def max_h0_count(dgm: PersistenceDiagram,
                 eps_values: np.ndarray) -> int:
    """Maximum beta_0 above 1 (number of separate clusters - 1)."""
    return max(dgm.betti(e, 0) for e in eps_values) - 1


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("Medical Imaging TDA Example")
    print("=" * 60)

    # Generate samples
    samples = {
        "Healthy (diffuse)": generate_healthy_tissue(60, seed=42),
        "Tumor ring": generate_tumor_ring(60, seed=42),
        "Metastatic clusters": generate_multi_cluster(3, 20, seed=42),
        "Figure-eight lesion": generate_figure_eight(80, seed=42),
    }

    eps_grid = np.linspace(0.0, 0.6, 100)
    diagrams = {}
    classifications = {}

    for name, pts in samples.items():
        dgm = compute_persistence(pts, max_dim=2, max_radius=1.0)
        diagrams[name] = dgm
        label = classify_sample(dgm)
        classifications[name] = label

        h1_pairs = dgm.by_dimension(1)
        max_h1 = max((p.persistence for p in h1_pairs), default=0.0)
        n_h1_sig = sum(1 for p in h1_pairs if p.persistence > 0.08)
        print(f"\n{name}:")
        print(f"  Classification : {label}")
        print(f"  H0 pairs       : {len(dgm.by_dimension(0))}")
        print(f"  H1 pairs       : {len(h1_pairs)}")
        print(f"  Max H1 persist : {max_h1:.4f}")
        print(f"  Significant H1 : {n_h1_sig}")

    # --- Bottleneck distances -----------------------------------------------
    names = list(samples.keys())
    print("\n--- Bottleneck distances (H1) ---")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            d = bottleneck_distance(diagrams[names[i]], diagrams[names[j]], dim=1)
            print(f"  {names[i]:25s} vs {names[j]:25s} : {d:.4f}")

    # --- Plotting -----------------------------------------------------------
    fig, axes = plt.subplots(4, 3, figsize=(16, 20))

    for row, (name, pts) in enumerate(samples.items()):
        dgm = diagrams[name]
        label = classifications[name]
        color = "green" if label == "healthy" else "red"

        # Point cloud
        ax0 = axes[row, 0]
        ax0.scatter(pts[:, 0], pts[:, 1], s=15, alpha=0.7, c=color)
        ax0.set_title(f"{name}\n[{label.upper()}]", fontsize=10)
        ax0.set_aspect("equal")
        ax0.set_xlim(-0.1, 1.1)
        ax0.set_ylim(-0.1, 1.1)

        # Persistence diagram
        plot_persistence_diagram(dgm, ax=axes[row, 1], show=False,
                                 title=f"PD: {name}")

        # Betti curves
        plot_betti_curves(dgm, dims=(0, 1), ax=axes[row, 2], show=False,
                          title=f"Betti: {name}")

    plt.tight_layout()
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "medical_imaging_results.png")
    plt.savefig(out_path, dpi=150)
    print(f"\nFigure saved to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
