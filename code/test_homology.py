#!/usr/bin/env python3
"""
test_homology.py -- Unit Tests for Persistent Homology
=======================================================

Tests the persistent homology implementation in tda_toolkit.py using
point clouds with known topological features.

Test cases:
  1. H0 of 3 disjoint points: beta_0 = 3 (at small epsilon)
  2. H0 of triangle vertices: beta_0 transitions from 3 -> 1 as epsilon
     increases past the edge length
  3. H1 of a hexagon (triangulated circle): beta_1 = 1
  4. H1 of a square with diagonal (contractible): beta_1 = 0
  5. H1 of an annulus point cloud: beta_1 = 1

Dependencies:
    numpy, tda_toolkit (local)

Author: Daniel R. Greer
Date: March 2026
"""

from __future__ import annotations

import os
import sys
import unittest
import numpy as np

# Ensure local imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tda_toolkit import (
    VietorisRipsComplex,
    UnionFind,
    compute_persistence,
    PersistenceDiagram,
    PersistencePair,
    bottleneck_distance,
)


class TestH0DisjointPoints(unittest.TestCase):
    """Test H0 of 3 widely separated (disjoint) points.

    At any filtration radius smaller than the minimum pairwise distance,
    there should be 3 connected components (beta_0 = 3).
    """

    def setUp(self):
        # Three points far apart: (0,0), (100,0), (0,100)
        self.points = np.array([
            [0.0, 0.0],
            [100.0, 0.0],
            [0.0, 100.0],
        ])

    def test_beta0_is_3_at_small_epsilon(self):
        """At epsilon < min distance, beta_0 should be 3."""
        dgm = compute_persistence(self.points, max_dim=2, max_radius=200.0)
        # At epsilon=1.0, all points are disjoint
        b0 = dgm.betti(1.0, dim=0)
        self.assertEqual(b0, 3,
                         f"Expected beta_0=3 at epsilon=1.0, got {b0}")

    def test_h0_persistence_pairs(self):
        """Should have 3 H0 pairs: one essential (inf), two that die."""
        dgm = compute_persistence(self.points, max_dim=2, max_radius=200.0)
        h0_pairs = dgm.by_dimension(0)
        # Count pairs: there should be 2 finite death + 1 infinite
        finite = [p for p in h0_pairs if np.isfinite(p.death)]
        infinite = [p for p in h0_pairs if np.isinf(p.death)]
        self.assertEqual(len(infinite), 1,
                         f"Expected 1 essential H0 class, got {len(infinite)}")
        self.assertEqual(len(finite), 2,
                         f"Expected 2 finite H0 pairs, got {len(finite)}")

    def test_all_born_at_zero(self):
        """All H0 classes should be born at filtration 0."""
        dgm = compute_persistence(self.points, max_dim=2, max_radius=200.0)
        h0_pairs = dgm.by_dimension(0)
        for p in h0_pairs:
            self.assertAlmostEqual(p.birth, 0.0, places=10,
                                   msg=f"H0 class born at {p.birth}, expected 0.0")


class TestH0Triangle(unittest.TestCase):
    """Test H0 of an equilateral triangle.

    Vertices of an equilateral triangle with side length s = 2.0.
    - At epsilon < s, beta_0 = 3 (all disconnected)
    - At epsilon = s, edges appear, beta_0 = 1 (all connected)
    """

    def setUp(self):
        # Equilateral triangle with side length 2.0
        s = 2.0
        self.points = np.array([
            [0.0, 0.0],
            [s, 0.0],
            [s / 2.0, s * np.sqrt(3) / 2.0],
        ])
        self.side_length = s

    def test_beta0_is_3_below_threshold(self):
        """Below the side length, beta_0 = 3."""
        dgm = compute_persistence(self.points, max_dim=2, max_radius=5.0)
        eps = self.side_length * 0.5  # Half the side length
        b0 = dgm.betti(eps, dim=0)
        self.assertEqual(b0, 3,
                         f"Expected beta_0=3 at epsilon={eps}, got {b0}")

    def test_beta0_is_1_above_threshold(self):
        """Above the side length, beta_0 = 1 (all connected)."""
        dgm = compute_persistence(self.points, max_dim=2, max_radius=5.0)
        eps = self.side_length * 1.5  # Well above side length
        b0 = dgm.betti(eps, dim=0)
        self.assertEqual(b0, 1,
                         f"Expected beta_0=1 at epsilon={eps}, got {b0}")

    def test_transition_occurs_at_side_length(self):
        """The H0 death values should equal the side length."""
        dgm = compute_persistence(self.points, max_dim=2, max_radius=5.0)
        h0_pairs = dgm.by_dimension(0)
        finite_deaths = sorted(
            [p.death for p in h0_pairs if np.isfinite(p.death)]
        )
        # All finite deaths should be at (or near) the side length
        for d in finite_deaths:
            self.assertAlmostEqual(
                d, self.side_length, places=5,
                msg=f"H0 death at {d}, expected ~{self.side_length}"
            )


class TestH1Hexagon(unittest.TestCase):
    """Test H1 of a hexagonal point cloud (approximation of S^1).

    Six points arranged in a regular hexagon approximate a circle.
    At a suitable filtration radius (where edges but not all diagonals
    are present), there should be one 1-cycle: beta_1 = 1.
    """

    def setUp(self):
        # Regular hexagon with radius 1.0
        n = 6
        theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
        self.points = np.column_stack([np.cos(theta), np.sin(theta)])
        # Side length of regular hexagon inscribed in unit circle = 1.0
        self.side_length = 1.0

    def test_h1_has_one_cycle(self):
        """At an appropriate filtration, beta_1 = 1."""
        dgm = compute_persistence(self.points, max_dim=2, max_radius=3.0)
        # The hexagonal cycle appears when edges of length 1.0 are added
        # and dies when the shorter diagonals (length sqrt(3) ~ 1.732) fill
        # in triangles. So at epsilon = 1.5, beta_1 should be 1.
        eps = 1.5
        b1 = dgm.betti(eps, dim=1)
        self.assertGreaterEqual(
            b1, 1,
            f"Expected beta_1 >= 1 at epsilon={eps} for hexagon, got {b1}"
        )

    def test_h1_persistence_pair_exists(self):
        """There should be at least one H1 persistence pair with
        significant persistence."""
        dgm = compute_persistence(self.points, max_dim=2, max_radius=3.0)
        h1_pairs = dgm.by_dimension(1)
        significant = [
            p for p in h1_pairs
            if np.isfinite(p.death) and p.persistence > 0.1
        ]
        self.assertGreater(
            len(significant), 0,
            "Expected at least one significant H1 persistence pair for hexagon"
        )

    def test_most_persistent_h1_born_at_side_length(self):
        """The most persistent H1 class should be born at the side length."""
        dgm = compute_persistence(self.points, max_dim=2, max_radius=3.0)
        h1_pairs = dgm.by_dimension(1)
        if not h1_pairs:
            self.fail("No H1 pairs found for hexagon")
        # Sort by persistence
        best = max(
            (p for p in h1_pairs if np.isfinite(p.death)),
            key=lambda p: p.persistence,
            default=None,
        )
        if best is None:
            self.fail("No finite H1 pairs found for hexagon")
        self.assertAlmostEqual(
            best.birth, self.side_length, places=3,
            msg=f"Most persistent H1 born at {best.birth}, "
                f"expected ~{self.side_length}"
        )


class TestH1SquareWithDiagonal(unittest.TestCase):
    """Test H1 of a square with a diagonal (contractible space).

    A square (4 points) with all edges AND a diagonal edge. The
    resulting complex at full filtration is contractible (homeomorphic
    to a disk), so beta_1 = 0.

    We test that at a large enough epsilon where all faces are present,
    any 1-cycles that formed earlier are killed.
    """

    def setUp(self):
        # Unit square: (0,0), (1,0), (1,1), (0,1)
        self.points = np.array([
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
        ])
        # The diagonal distance is sqrt(2) ~ 1.414

    def test_h1_is_zero_at_full_filtration(self):
        """At the maximum filtration (all simplices included), beta_1 = 0."""
        dgm = compute_persistence(self.points, max_dim=2, max_radius=2.0)
        # At epsilon > sqrt(2), all edges including diagonals are present,
        # and all triangles fill in, making the space contractible
        eps = 1.5  # > sqrt(2)
        b1 = dgm.betti(eps, dim=1)
        self.assertEqual(
            b1, 0,
            f"Expected beta_1=0 for contractible square at epsilon={eps}, got {b1}"
        )

    def test_h1_pairs_all_die(self):
        """Any H1 classes that appear should also die (no essential H1)."""
        dgm = compute_persistence(self.points, max_dim=2, max_radius=2.0)
        h1_pairs = dgm.by_dimension(1)
        essential_h1 = [p for p in h1_pairs if np.isinf(p.death)]
        self.assertEqual(
            len(essential_h1), 0,
            f"Expected no essential H1 classes for contractible square, "
            f"got {len(essential_h1)}"
        )


class TestH1Annulus(unittest.TestCase):
    """Test H1 of an annulus-shaped point cloud.

    Points are sampled from an annulus (ring) in R^2 with inner radius r
    and outer radius R. The fundamental group is Z, so beta_1 = 1.
    """

    def setUp(self):
        np.random.seed(42)
        n = 30
        # Annulus: inner radius 0.8, outer radius 1.2
        r_inner, r_outer = 0.8, 1.2
        theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
        radii = np.random.uniform(r_inner, r_outer, n)
        self.points = np.column_stack([
            radii * np.cos(theta),
            radii * np.sin(theta),
        ])

    def test_h1_detects_the_hole(self):
        """The persistent homology should detect the central hole (beta_1=1
        at an appropriate filtration)."""
        dgm = compute_persistence(self.points, max_dim=2, max_radius=3.0)
        # At the right filtration, beta_1 should be 1
        h1_pairs = [
            p for p in dgm.by_dimension(1) if np.isfinite(p.death)
        ]
        if not h1_pairs:
            self.fail("No H1 pairs found for annulus point cloud")

        # The most persistent H1 class corresponds to the hole
        most_persistent = max(h1_pairs, key=lambda p: p.persistence)
        self.assertGreater(
            most_persistent.persistence, 0.2,
            f"Most persistent H1 class has persistence "
            f"{most_persistent.persistence:.3f}, expected > 0.2 for annulus"
        )

        # Check beta_1 = 1 at the midpoint of the most persistent pair
        eps = (most_persistent.birth + most_persistent.death) / 2.0
        b1 = dgm.betti(eps, dim=1)
        self.assertGreaterEqual(
            b1, 1,
            f"Expected beta_1 >= 1 at epsilon={eps:.3f} for annulus, got {b1}"
        )

    def test_beta0_is_1_when_connected(self):
        """At a large enough filtration, the annulus is connected (beta_0=1)."""
        dgm = compute_persistence(self.points, max_dim=2, max_radius=3.0)
        # Points are at most ~0.5 apart along the ring; at eps=1.0 all connected
        b0 = dgm.betti(1.0, dim=0)
        self.assertEqual(
            b0, 1,
            f"Expected beta_0=1 at epsilon=1.0 for annulus, got {b0}"
        )


class TestPersistenceDiagramAPI(unittest.TestCase):
    """Test the PersistenceDiagram API methods."""

    def test_betti_curve(self):
        """Betti curve should return arrays of correct shape."""
        dgm = PersistenceDiagram(pairs=[
            PersistencePair(0.0, np.inf, 0),
            PersistencePair(0.0, 1.0, 0),
            PersistencePair(0.5, 1.5, 1),
        ])
        filts, bettis = dgm.betti_curve(dim=0, num_points=50)
        self.assertEqual(len(filts), 50)
        self.assertEqual(len(bettis), 50)

    def test_max_death(self):
        """max_death should return the largest finite death."""
        dgm = PersistenceDiagram(pairs=[
            PersistencePair(0.0, np.inf, 0),
            PersistencePair(0.0, 2.5, 0),
            PersistencePair(0.5, 1.5, 1),
        ])
        self.assertAlmostEqual(dgm.max_death, 2.5)

    def test_bottleneck_self_distance(self):
        """Bottleneck distance of a diagram to itself should be 0."""
        points = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3)/2]])
        dgm = compute_persistence(points, max_dim=2, max_radius=3.0)
        dist = bottleneck_distance(dgm, dgm, dim=1)
        self.assertAlmostEqual(dist, 0.0, places=10)

    def test_io_roundtrip_json(self):
        """JSON export/import should preserve pairs."""
        import tempfile, os
        dgm = PersistenceDiagram(pairs=[
            PersistencePair(0.0, 1.0, 0),
            PersistencePair(0.5, 2.0, 1),
        ])
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            dgm.to_json(path)
            loaded = PersistenceDiagram.from_json(path)
            self.assertEqual(len(loaded.pairs), 2)
            self.assertAlmostEqual(loaded.pairs[0].birth, 0.0)
            self.assertAlmostEqual(loaded.pairs[1].death, 2.0)
        finally:
            os.unlink(path)


class TestUnionFind(unittest.TestCase):
    """Test the Union-Find data structure."""

    def test_initially_disjoint(self):
        uf = UnionFind(5)
        for i in range(5):
            self.assertEqual(uf.find(i), i)

    def test_union_merges(self):
        uf = UnionFind(5)
        uf.union(0, 1)
        self.assertEqual(uf.find(0), uf.find(1))

    def test_transitive_union(self):
        uf = UnionFind(5)
        uf.union(0, 1)
        uf.union(1, 2)
        self.assertEqual(uf.find(0), uf.find(2))


class TestVietorisRipsComplex(unittest.TestCase):
    """Test Vietoris-Rips complex construction."""

    def test_single_point(self):
        points = np.array([[0.0, 0.0]])
        vr = VietorisRipsComplex(points, max_dim=2)
        self.assertEqual(vr.simplex_count(), {0: 1})

    def test_two_close_points(self):
        points = np.array([[0.0, 0.0], [0.5, 0.0]])
        vr = VietorisRipsComplex(points, max_dim=2, max_radius=1.0)
        counts = vr.simplex_count()
        self.assertEqual(counts[0], 2)  # 2 vertices
        self.assertEqual(counts[1], 1)  # 1 edge

    def test_triangle(self):
        """Three close points should form a 2-simplex (triangle)."""
        points = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.5]])
        vr = VietorisRipsComplex(points, max_dim=2, max_radius=2.0)
        counts = vr.simplex_count()
        self.assertEqual(counts[0], 3)
        self.assertEqual(counts[1], 3)
        self.assertEqual(counts.get(2, 0), 1)


if __name__ == "__main__":
    # Run with verbose output
    unittest.main(verbosity=2)
