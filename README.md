# Topological Data Analysis Toolkit

A pure-Python toolkit for persistent homology computation and topological
data analysis, with applications to medical imaging and financial networks.

## Features

- **Vietoris-Rips complex** construction from arbitrary point clouds
- **Persistent homology** computation for H0 (connected components) and H1 (loops)
- **Persistence diagrams**, barcodes, and Betti curve plotting
- **Betti numbers** at any filtration value
- **Bottleneck distance** between persistence diagrams
- **Persistence landscapes** for statistical analysis
- **CSV/JSON import/export** for persistence data
- Two complete application examples (medical imaging, financial networks)

## Installation

### Requirements

- Python 3.9+
- NumPy
- SciPy
- Matplotlib
- NetworkX (for the financial network example)

### Setup

```bash
pip install numpy scipy matplotlib networkx
```

No additional installation is needed. The toolkit is a single-file module.

## Quick Start

```python
import numpy as np
from code.tda_toolkit import compute_persistence, plot_persistence_diagram

# Generate a noisy circle
n = 50
theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
points = np.column_stack([np.cos(theta), np.sin(theta)])
points += 0.1 * np.random.randn(n, 2)

# Compute persistent homology
dgm = compute_persistence(points, max_dim=2, max_radius=2.5)

# Plot the persistence diagram
plot_persistence_diagram(dgm)

# Check Betti numbers at a specific scale
print(f"beta_0 at eps=0.5: {dgm.betti(0.5, 0)}")
print(f"beta_1 at eps=0.5: {dgm.betti(0.5, 1)}")
```

## API Reference

### Core Data Structures

#### `PersistencePair(birth, death, dimension)`
A single birth-death pair. Attributes:
- `birth` (float): filtration value at which the feature appears
- `death` (float): filtration value at which the feature disappears (`np.inf` for immortal features)
- `dimension` (int): homological dimension (0 = components, 1 = loops)
- `persistence` (property): lifetime `death - birth`

#### `PersistenceDiagram`
A collection of `PersistencePair` objects. Methods:
- `by_dimension(dim)` -- filter pairs by homological dimension
- `betti(filtration, dim)` -- compute Betti number at a filtration value
- `betti_curve(dim, num_points, filt_range)` -- compute Betti number curve
- `to_json(path)` / `from_json(path)` -- JSON serialization
- `to_csv(path)` / `from_csv(path)` -- CSV serialization

### Core Functions

#### `compute_persistence(points, max_dim=2, max_radius=None)`
Compute persistent homology of a point cloud.

**Parameters:**
- `points` (ndarray, shape (n, d)): input point cloud
- `max_dim` (int): maximum simplex dimension (default 2)
- `max_radius` (float or None): maximum filtration radius

**Returns:** `PersistenceDiagram`

#### `bottleneck_distance(dgm1, dgm2, dim=1)`
Compute the (approximate) bottleneck distance between two persistence diagrams.

#### `persistence_landscape(dgm, dim=1, k=1, num_points=200, filt_range=None)`
Compute the k-th persistence landscape function. Returns `(t_values, landscape_values)`.

### Plotting Functions

- `plot_persistence_diagram(dgm, title, ax, show)` -- standard birth-vs-death diagram
- `plot_barcode(dgm, title, ax, show)` -- horizontal barcode plot
- `plot_betti_curves(dgm, dims, title, ax, show)` -- Betti number curves

### Vietoris-Rips Complex

#### `VietorisRipsComplex(points, max_dim=2, max_radius=None)`
Builds the filtered simplicial complex. Attributes:
- `simplices` (dict): maps simplex tuples to their filtration values
- `simplex_count()` -- returns a dict of simplex counts per dimension

## Examples

### Medical Imaging Example

```bash
python code/medical_imaging_example.py
```

Generates four synthetic tissue samples and classifies them using
topological features:

| Sample                | H1 Features | Classification |
|-----------------------|-------------|----------------|
| Healthy (diffuse)     | 0           | Healthy        |
| Tumor ring            | 1           | Pathological   |
| Metastatic clusters   | 0           | Healthy        |
| Figure-eight lesion   | 2           | Pathological   |

The classifier uses the maximum H1 persistence as a discriminator:
samples with persistent loops (above a threshold) are flagged as
pathological.

### Financial Network Example

```bash
python code/financial_network_example.py
```

Simulates an interbank lending network over 20 time steps with a crisis
onset at t=10. Tracks:

- Time-varying Betti numbers (beta_0, beta_1)
- Crisis motif counts (bilateral cycles, triangle cycles, fan-in/fan-out)
- A composite systemic risk indicator

The risk indicator rises sharply after the crisis onset as bilateral
lending cycles proliferate in the network core.

## File Structure

```
TopologicalDataAnalysis/
  README.md
  code/
    tda_toolkit.py               # Core TDA library
    medical_imaging_example.py   # Medical imaging application
    financial_network_example.py # Financial network application
  paper/
    tda_applications.tex         # LaTeX paper
```

## Performance Notes

The toolkit uses a straightforward implementation suitable for small to
medium point clouds (up to ~200 points for H1). For larger datasets,
consider using optimized libraries such as Ripser, GUDHI, or Dionysus,
which use more efficient algorithms and data structures.

The Vietoris-Rips construction enumerates all simplices up to the
specified dimension, so complexity grows combinatorially with point
count. The `max_radius` parameter can be used to limit the filtration
range and reduce the number of simplices.

## License

MIT License
