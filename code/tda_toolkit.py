"""
Topological Data Analysis Toolkit
==================================

A pure-Python toolkit for persistent homology computation and topological
data analysis.  Relies only on NumPy / SciPy / Matplotlib.

Features
--------
* Vietoris-Rips complex construction from point clouds
* Persistent homology computation (birth-death pairs) for H0 and H1
* Persistence diagram and barcode plotting
* Betti number computation at any filtration value
* Bottleneck distance between persistence diagrams
* Persistence landscape functions for statistical analysis
* CSV / JSON import / export for persistence data

Author: Research II Project
License: MIT
"""

from __future__ import annotations

import csv
import json
import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import pdist, squareform

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PersistencePair:
    """A single (birth, death) pair in a persistence diagram.

    Parameters
    ----------
    birth : float
        Filtration value at which the feature appears.
    death : float
        Filtration value at which the feature disappears.
        ``np.inf`` for features that never die.
    dimension : int
        Homological dimension (0 for components, 1 for loops, ...).
    """
    birth: float
    death: float
    dimension: int

    @property
    def persistence(self) -> float:
        """Lifetime of the feature."""
        return self.death - self.birth

    def __repr__(self) -> str:
        return (f"PersistencePair(dim={self.dimension}, "
                f"birth={self.birth:.4f}, death={self.death:.4f})")


@dataclass
class PersistenceDiagram:
    """Collection of persistence pairs produced by a filtration.

    Attributes
    ----------
    pairs : list[PersistencePair]
        All birth-death pairs.
    """
    pairs: List[PersistencePair] = field(default_factory=list)

    # -- Accessors -----------------------------------------------------------

    def by_dimension(self, dim: int) -> List[PersistencePair]:
        """Return pairs of a given homological dimension."""
        return [p for p in self.pairs if p.dimension == dim]

    @property
    def max_death(self) -> float:
        """Largest finite death value (useful for plotting)."""
        finite = [p.death for p in self.pairs if np.isfinite(p.death)]
        return max(finite) if finite else 0.0

    @property
    def max_filtration(self) -> float:
        """Largest filtration value that appears."""
        vals = []
        for p in self.pairs:
            vals.append(p.birth)
            if np.isfinite(p.death):
                vals.append(p.death)
        return max(vals) if vals else 0.0

    # -- Betti numbers -------------------------------------------------------

    def betti(self, filtration: float, dim: int) -> int:
        """Compute the Betti number beta_dim at a given filtration value.

        Parameters
        ----------
        filtration : float
            The filtration parameter epsilon.
        dim : int
            Homological dimension.

        Returns
        -------
        int
            The Betti number.
        """
        count = 0
        for p in self.pairs:
            if p.dimension == dim and p.birth <= filtration:
                if p.death > filtration or np.isinf(p.death):
                    count += 1
        return count

    def betti_curve(self, dim: int, num_points: int = 200,
                    filt_range: Optional[Tuple[float, float]] = None
                    ) -> Tuple[NDArray, NDArray]:
        """Compute the Betti curve (Betti number vs filtration).

        Parameters
        ----------
        dim : int
            Homological dimension.
        num_points : int
            Number of sample points on the filtration axis.
        filt_range : tuple, optional
            (min, max) filtration range.  Inferred if *None*.

        Returns
        -------
        filtrations : ndarray, shape (num_points,)
        betti_values : ndarray, shape (num_points,)
        """
        if filt_range is None:
            filt_range = (0.0, self.max_filtration * 1.1 + 1e-6)
        filts = np.linspace(filt_range[0], filt_range[1], num_points)
        bettis = np.array([self.betti(f, dim) for f in filts])
        return filts, bettis

    # -- I/O -----------------------------------------------------------------

    def to_dict_list(self) -> List[Dict]:
        """Serialize pairs to a list of dicts."""
        return [
            {"birth": p.birth, "death": p.death, "dimension": p.dimension}
            for p in self.pairs
        ]

    @classmethod
    def from_dict_list(cls, data: List[Dict]) -> "PersistenceDiagram":
        """Deserialize from a list of dicts."""
        pairs = [
            PersistencePair(
                birth=d["birth"],
                death=d["death"],
                dimension=d["dimension"],
            )
            for d in data
        ]
        return cls(pairs=pairs)

    def to_json(self, path: str) -> None:
        """Export persistence diagram to a JSON file."""
        with open(path, "w") as fh:
            json.dump(self.to_dict_list(), fh, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "PersistenceDiagram":
        """Load persistence diagram from a JSON file."""
        with open(path) as fh:
            data = json.load(fh)
        return cls.from_dict_list(data)

    def to_csv(self, path: str) -> None:
        """Export persistence diagram to a CSV file."""
        with open(path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["dimension", "birth", "death"])
            writer.writeheader()
            for p in self.pairs:
                writer.writerow({"dimension": p.dimension,
                                 "birth": p.birth, "death": p.death})

    @classmethod
    def from_csv(cls, path: str) -> "PersistenceDiagram":
        """Load persistence diagram from a CSV file."""
        pairs: List[PersistencePair] = []
        with open(path) as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                pairs.append(PersistencePair(
                    birth=float(row["birth"]),
                    death=float(row["death"]),
                    dimension=int(row["dimension"]),
                ))
        return cls(pairs=pairs)


# ---------------------------------------------------------------------------
# Simplicial complex and Vietoris-Rips filtration
# ---------------------------------------------------------------------------

class VietorisRipsComplex:
    """Build a Vietoris-Rips filtration from a point cloud.

    Parameters
    ----------
    points : ndarray, shape (n, d)
        Point cloud in R^d.
    max_dim : int
        Maximum simplex dimension to include (default 2 gives edges + triangles).
    max_radius : float or None
        Maximum filtration radius.  *None* means use the diameter.
    """

    def __init__(self, points: NDArray, max_dim: int = 2,
                 max_radius: Optional[float] = None) -> None:
        self.points = np.asarray(points, dtype=float)
        self.n = len(self.points)
        self.max_dim = max_dim
        self.dist_matrix = squareform(pdist(self.points))
        if max_radius is None:
            self.max_radius = float(self.dist_matrix.max())
        else:
            self.max_radius = max_radius
        # simplex -> filtration value
        self.simplices: Dict[Tuple[int, ...], float] = {}
        self._build()

    def _build(self) -> None:
        """Enumerate simplices up to max_dim with their filtration values."""
        # 0-simplices (vertices) are born at 0
        for i in range(self.n):
            self.simplices[(i,)] = 0.0

        # Higher-dimensional simplices
        for dim in range(1, self.max_dim + 1):
            for combo in itertools.combinations(range(self.n), dim + 1):
                # Filtration value = max pairwise distance
                filt = max(self.dist_matrix[i, j]
                           for i, j in itertools.combinations(combo, 2))
                if filt <= self.max_radius:
                    self.simplices[tuple(sorted(combo))] = filt

    def simplex_count(self) -> Dict[int, int]:
        """Number of simplices per dimension."""
        counts: Dict[int, int] = {}
        for s in self.simplices:
            d = len(s) - 1
            counts[d] = counts.get(d, 0) + 1
        return counts


# ---------------------------------------------------------------------------
# Persistent homology (union-find for H0, boundary-matrix for H1)
# ---------------------------------------------------------------------------

class UnionFind:
    """Weighted quick-union with path compression."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        """Return True if a merge happened (i.e. a and b were disjoint)."""
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def _compute_h0(vr: VietorisRipsComplex) -> List[PersistencePair]:
    """Compute 0-dimensional persistent homology via union-find."""
    edges = [(filt, s) for s, filt in vr.simplices.items() if len(s) == 2]
    edges.sort(key=lambda x: x[0])

    uf = UnionFind(vr.n)
    birth_time = {i: 0.0 for i in range(vr.n)}
    pairs: List[PersistencePair] = []

    for filt, (u, v) in edges:
        ru, rv = uf.find(u), uf.find(v)
        if ru != rv:
            # The younger component dies
            if birth_time[ru] < birth_time[rv]:
                older, younger = ru, rv
            elif birth_time[rv] < birth_time[ru]:
                older, younger = rv, ru
            else:
                older, younger = ru, rv  # arbitrary tie-break

            pairs.append(PersistencePair(
                birth=birth_time[younger], death=filt, dimension=0))
            uf.union(older, younger)
            # Ensure root keeps older birth
            new_root = uf.find(older)
            birth_time[new_root] = min(birth_time[older], birth_time[younger])

    # The final component that never dies
    roots = set(uf.find(i) for i in range(vr.n))
    for r in roots:
        pairs.append(PersistencePair(
            birth=birth_time[r], death=np.inf, dimension=0))

    return pairs


def _compute_h1(vr: VietorisRipsComplex) -> List[PersistencePair]:
    """Compute 1-dimensional persistent homology via boundary-matrix reduction.

    Uses the standard algorithm with column operations over Z/2Z.
    """
    # Collect edges and triangles sorted by filtration
    edges = sorted(
        [(filt, s) for s, filt in vr.simplices.items() if len(s) == 2],
        key=lambda x: (x[0], x[1]),
    )
    triangles = sorted(
        [(filt, s) for s, filt in vr.simplices.items() if len(s) == 3],
        key=lambda x: (x[0], x[1]),
    )

    edge_index = {s: i for i, (_, s) in enumerate(edges)}
    m_edges = len(edges)

    # Boundary matrix columns (one per triangle) as sets of edge indices (Z/2)
    columns: List[set] = []
    col_filts: List[float] = []
    for filt, tri in triangles:
        boundary: set = set()
        faces = list(itertools.combinations(tri, 2))
        for face in faces:
            face = tuple(sorted(face))
            if face in edge_index:
                idx = edge_index[face]
                boundary.symmetric_difference_update({idx})
        columns.append(boundary)
        col_filts.append(filt)

    # Standard reduction
    pivot_to_col: Dict[int, int] = {}
    for j in range(len(columns)):
        while columns[j]:
            pivot = max(columns[j])
            if pivot in pivot_to_col:
                k = pivot_to_col[pivot]
                columns[j].symmetric_difference_update(columns[k])
            else:
                pivot_to_col[pivot] = j
                break

    # Pairs: pivot edge is killed by the triangle column
    killed_edges = set()
    pairs: List[PersistencePair] = []
    for pivot_edge, col_idx in pivot_to_col.items():
        edge_filt = edges[pivot_edge][0]
        tri_filt = col_filts[col_idx]
        if tri_filt > edge_filt + 1e-14:
            pairs.append(PersistencePair(
                birth=edge_filt, death=tri_filt, dimension=1))
        killed_edges.add(pivot_edge)

    return pairs


def compute_persistence(points: NDArray, max_dim: int = 2,
                        max_radius: Optional[float] = None
                        ) -> PersistenceDiagram:
    """Compute persistent homology of a point cloud.

    Parameters
    ----------
    points : ndarray, shape (n, d)
        Point cloud.
    max_dim : int
        Maximum simplex dimension (default 2).
    max_radius : float or None
        Maximum filtration radius.

    Returns
    -------
    PersistenceDiagram
    """
    vr = VietorisRipsComplex(points, max_dim=max_dim, max_radius=max_radius)
    pairs = _compute_h0(vr)
    if max_dim >= 2:
        pairs.extend(_compute_h1(vr))
    return PersistenceDiagram(pairs=pairs)


# ---------------------------------------------------------------------------
# Bottleneck distance
# ---------------------------------------------------------------------------

def bottleneck_distance(dgm1: PersistenceDiagram,
                        dgm2: PersistenceDiagram,
                        dim: int = 1) -> float:
    """Compute the bottleneck distance between two persistence diagrams.

    Uses the greedy approximation: iteratively match the pair with the
    largest unmatched persistence, using diagonal projections for unmatched
    points.

    Parameters
    ----------
    dgm1, dgm2 : PersistenceDiagram
    dim : int
        Homological dimension to compare.

    Returns
    -------
    float
        Approximate bottleneck distance.
    """
    pts1 = np.array([[p.birth, p.death] for p in dgm1.by_dimension(dim)
                      if np.isfinite(p.death)])
    pts2 = np.array([[p.birth, p.death] for p in dgm2.by_dimension(dim)
                      if np.isfinite(p.death)])

    if len(pts1) == 0 and len(pts2) == 0:
        return 0.0

    # Project unmatched points to the diagonal
    def _diag_dist(pt: NDArray) -> float:
        return float(abs(pt[1] - pt[0]) / 2.0)

    def _pair_dist(a: NDArray, b: NDArray) -> float:
        return float(max(abs(a[0] - b[0]), abs(a[1] - b[1])))

    # Build cost matrix with diagonal option
    n1, n2 = len(pts1), len(pts2)
    n = max(n1, n2)
    if n == 0:
        # One diagram has points, the other does not
        all_pts = pts1 if n1 > 0 else pts2
        return max(_diag_dist(p) for p in all_pts)

    cost = np.full((n, n), 0.0)
    for i in range(n):
        for j in range(n):
            if i < n1 and j < n2:
                cost[i, j] = _pair_dist(pts1[i], pts2[j])
            elif i < n1:
                cost[i, j] = _diag_dist(pts1[i])
            elif j < n2:
                cost[i, j] = _diag_dist(pts2[j])

    # Greedy matching (approximate)
    used_rows: set = set()
    used_cols: set = set()
    max_cost = 0.0
    for _ in range(n):
        best_val = np.inf
        best_r, best_c = 0, 0
        for r in range(n):
            if r in used_rows:
                continue
            for c in range(n):
                if c in used_cols:
                    continue
                if cost[r, c] < best_val:
                    best_val = cost[r, c]
                    best_r, best_c = r, c
        used_rows.add(best_r)
        used_cols.add(best_c)
        max_cost = max(max_cost, best_val)

    return max_cost


# ---------------------------------------------------------------------------
# Persistence landscapes
# ---------------------------------------------------------------------------

def persistence_landscape(dgm: PersistenceDiagram, dim: int = 1,
                          k: int = 1, num_points: int = 200,
                          filt_range: Optional[Tuple[float, float]] = None
                          ) -> Tuple[NDArray, NDArray]:
    """Compute the k-th persistence landscape function.

    The k-th landscape lambda_k(t) is the k-th largest value of the tent
    functions at filtration value t.

    Parameters
    ----------
    dgm : PersistenceDiagram
    dim : int
        Homological dimension.
    k : int
        Landscape layer (1-indexed).
    num_points : int
        Discretization resolution.
    filt_range : tuple, optional
        (min, max) filtration range.

    Returns
    -------
    t_values : ndarray
    landscape_values : ndarray
    """
    finite_pairs = [(p.birth, p.death) for p in dgm.by_dimension(dim)
                    if np.isfinite(p.death)]
    if not finite_pairs:
        rng = filt_range or (0.0, 1.0)
        t = np.linspace(rng[0], rng[1], num_points)
        return t, np.zeros(num_points)

    births = np.array([b for b, _ in finite_pairs])
    deaths = np.array([d for _, d in finite_pairs])

    if filt_range is None:
        filt_range = (float(births.min()), float(deaths.max()))

    t = np.linspace(filt_range[0], filt_range[1], num_points)
    # Tent function for each pair
    tent_vals = np.zeros((len(finite_pairs), num_points))
    for i, (b, d) in enumerate(finite_pairs):
        mid = (b + d) / 2.0
        for j, tj in enumerate(t):
            if b <= tj <= mid:
                tent_vals[i, j] = tj - b
            elif mid < tj <= d:
                tent_vals[i, j] = d - tj

    # k-th landscape is the k-th largest tent value at each t
    landscape = np.zeros(num_points)
    for j in range(num_points):
        col = np.sort(tent_vals[:, j])[::-1]
        if k - 1 < len(col):
            landscape[j] = col[k - 1]

    return t, landscape


# ---------------------------------------------------------------------------
# Plotting utilities
# ---------------------------------------------------------------------------

def plot_persistence_diagram(dgm: PersistenceDiagram,
                             title: str = "Persistence Diagram",
                             ax=None, show: bool = True) -> None:
    """Plot a persistence diagram (birth vs death).

    Parameters
    ----------
    dgm : PersistenceDiagram
    title : str
    ax : matplotlib Axes, optional
    show : bool
        Whether to call plt.show().
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))

    colors = {0: "tab:blue", 1: "tab:orange", 2: "tab:green"}
    labels_added: set = set()
    max_val = dgm.max_filtration * 1.15 + 0.1

    for p in dgm.pairs:
        d = p.death if np.isfinite(p.death) else max_val
        c = colors.get(p.dimension, "tab:gray")
        label = f"H{p.dimension}" if p.dimension not in labels_added else None
        ax.scatter(p.birth, d, c=c, s=30, label=label, zorder=3)
        labels_added.add(p.dimension)

    ax.plot([0, max_val], [0, max_val], "k--", alpha=0.3, label="diagonal")
    ax.set_xlabel("Birth")
    ax.set_ylabel("Death")
    ax.set_title(title)
    ax.legend()
    ax.set_xlim(-0.05, max_val)
    ax.set_ylim(-0.05, max_val)
    ax.set_aspect("equal")

    if show:
        plt.tight_layout()
        plt.show()


def plot_barcode(dgm: PersistenceDiagram,
                 title: str = "Persistence Barcode",
                 ax=None, show: bool = True) -> None:
    """Plot a persistence barcode.

    Parameters
    ----------
    dgm : PersistenceDiagram
    title : str
    ax : matplotlib Axes, optional
    show : bool
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))

    colors = {0: "tab:blue", 1: "tab:orange", 2: "tab:green"}
    max_val = dgm.max_filtration * 1.15 + 0.1
    sorted_pairs = sorted(dgm.pairs, key=lambda p: (p.dimension, p.birth))

    for idx, p in enumerate(sorted_pairs):
        d = p.death if np.isfinite(p.death) else max_val
        c = colors.get(p.dimension, "tab:gray")
        ax.barh(idx, d - p.birth, left=p.birth, height=0.6, color=c, alpha=0.8)

    ax.set_xlabel("Filtration value")
    ax.set_ylabel("Feature index")
    ax.set_title(title)

    if show:
        plt.tight_layout()
        plt.show()


def plot_betti_curves(dgm: PersistenceDiagram,
                      dims: Sequence[int] = (0, 1),
                      title: str = "Betti Curves",
                      ax=None, show: bool = True) -> None:
    """Plot Betti number curves for selected dimensions.

    Parameters
    ----------
    dgm : PersistenceDiagram
    dims : sequence of int
    title : str
    ax : matplotlib Axes, optional
    show : bool
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))

    for dim in dims:
        filts, bettis = dgm.betti_curve(dim)
        ax.plot(filts, bettis, label=f"$\\beta_{dim}$", linewidth=2)

    ax.set_xlabel("Filtration value")
    ax.set_ylabel("Betti number")
    ax.set_title(title)
    ax.legend()

    if show:
        plt.tight_layout()
        plt.show()


# ---------------------------------------------------------------------------
# Example / demo
# ---------------------------------------------------------------------------

def _demo():
    """Run a small demonstration of the toolkit."""
    import matplotlib.pyplot as plt

    np.random.seed(42)

    # Generate a noisy circle
    n = 40
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    circle = np.column_stack([np.cos(theta), np.sin(theta)])
    circle += 0.1 * np.random.randn(n, 2)

    print("=== TDA Toolkit Demo ===")
    print(f"Point cloud: {n} points on a noisy circle in R^2")

    # Compute persistence
    dgm = compute_persistence(circle, max_dim=2, max_radius=2.0)
    print(f"\nPersistence pairs computed: {len(dgm.pairs)}")
    for dim in (0, 1):
        pairs = dgm.by_dimension(dim)
        print(f"  H{dim}: {len(pairs)} pairs")
        for p in sorted(pairs, key=lambda x: -x.persistence)[:3]:
            print(f"    {p}")

    # Betti numbers at a chosen filtration
    eps = 0.5
    b0 = dgm.betti(eps, 0)
    b1 = dgm.betti(eps, 1)
    print(f"\nBetti numbers at epsilon={eps}: beta_0={b0}, beta_1={b1}")

    # Bottleneck distance to itself (should be 0)
    bd = bottleneck_distance(dgm, dgm, dim=1)
    print(f"Bottleneck distance to itself: {bd:.6f}")

    # Export / import round-trip
    dgm.to_json("demo_persistence.json")
    dgm_loaded = PersistenceDiagram.from_json("demo_persistence.json")
    print(f"\nJSON round-trip: {len(dgm_loaded.pairs)} pairs recovered")

    dgm.to_csv("demo_persistence.csv")
    dgm_loaded2 = PersistenceDiagram.from_csv("demo_persistence.csv")
    print(f"CSV  round-trip: {len(dgm_loaded2.pairs)} pairs recovered")

    # Landscape
    t, lam1 = persistence_landscape(dgm, dim=1, k=1)
    print(f"\nPersistence landscape (k=1, H1): max={lam1.max():.4f}")

    # Plots
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    plot_persistence_diagram(dgm, ax=axes[0], show=False,
                             title="Persistence Diagram")
    plot_barcode(dgm, ax=axes[1], show=False, title="Barcode")
    plot_betti_curves(dgm, ax=axes[2], show=False, title="Betti Curves")
    plt.tight_layout()
    plt.savefig("tda_demo_output.png", dpi=150)
    print("\nPlots saved to tda_demo_output.png")
    plt.show()


if __name__ == "__main__":
    _demo()
