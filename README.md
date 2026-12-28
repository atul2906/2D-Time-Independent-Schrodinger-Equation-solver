# 2D Time-Independent Schrödinger Equation Solver

![Physics Benchmark Tests](https://github.com/atul2906/2D-Time-Independent-Schrodinger-Equation-solver/actions/workflows/tests.yml/badge.svg)
![Python](https://shields.io/badge/python-3.10%2B-blue)

A numerical quantum mechanics solver built in Python that computes the quantized energy eigenvalues and stationary-state probability densities $|\psi(x, y)|^2$ of an electron subjected to arbitrary user-defined 2D potentials.

---

## Visual Showcase

### 2D Quantum Harmonic Oscillator ($k = 1.0\,\mathrm{N/m}$, 5 Lowest States)
![2D Harmonic Oscillator Eigenstates](assets/harmonic.png)

---

## Physics & Numerical Formulation

The solver finds stationary solutions to the 2D Time-Independent Schrödinger Equation (TISE):

$$
-\frac{\hbar^2}{2m_e}\nabla^2\psi(x,y) + V(x,y)\psi(x,y) = E\psi(x,y)
$$

where:
* $\hbar \approx 1.05457 \times 10^{-34}\,\mathrm{J\cdot s}$ is the reduced Planck constant,
* $m_e \approx 9.10938 \times 10^{-31}\,\mathrm{kg}$ is the electron rest mass,
* $\nabla^2 = \frac{\partial^2}{\partial x^2} + \frac{\partial^2}{\partial y^2}$ is the 2D Laplacian operator,
* $V(x,y)$ is the user-defined potential energy landscape, and
* $E$ and $\psi(x,y)$ are the quantized energy levels and spatial wavefunctions.

### Finite-Difference Discretization

1. **Grid Discretization:** The continuous 2D domain (defaulting to $[-1\,\mathrm{nm}, 1\,\mathrm{nm}] \times [-1\,\mathrm{nm}, 1\,\mathrm{nm}]$, a $2\,\mathrm{nm} \times 2\,\mathrm{nm}$ box) is mapped onto an $N \times N$ uniform spatial mesh with step size $\Delta x = \Delta y$.
2. **2D Sparse Laplacian:** The 1D second-derivative finite-difference matrix $D_{1D}$ ($N \times N$ tridiagonal) is lifted to 2D via the Kronecker sum:

   $$
   \nabla^2_{2D} = D_{1D} \otimes I_N + I_N \otimes D_{1D}
   $$

   producing a sparse $N^2 \times N^2$ matrix that supports both **Dirichlet (hard-wall)** and **periodic (wrap-around)** boundary conditions.
3. **Eigenvalue Solver:** Combining the kinetic operator with the diagonal potential matrix forms the discrete Hamiltonian $\hat{H}$. The lowest $k$ bound eigenstates are computed via `scipy.sparse.linalg.eigsh` (Implicitly Restarted Lanczos Method) acting on a flattened $N^2 \times 1$ state vector.

---

## Features & Built-in Presets

* **Sandboxed Math Expression Parser:** Enter any custom potential formula at runtime using `x`, `y`, `r` (in $\mathrm{nm}$) and energy in $\mathrm{eV}$—supporting `sin`, `cos`, `tan`, `exp`, `sqrt`, `abs`, `log`, `where`, `pi`, `e`, and `^` exponentiation.
* **Automatic Unit Conversion:** Converts intuitive nanometer/electron-volt inputs into SI units internally and normalizes every eigenstate so $\iint |\psi(x,y)|^2\,dx\,dy = 1$.
* **Multi-Panel 3D Visualization:** Renders the potential energy surface $V(x,y)$ alongside all computed 3D probability density distributions in a single summary grid.

### Supported Presets

| Preset Name | Formula ($x, y, r$ in $\mathrm{nm}$, output in $\mathrm{eV}$) | Physical System |
| :--- | :--- | :--- |
| `0` | `0` | 2D Infinite Square Well (hard walls) |
| `harmonic` | $\frac{1}{2}k r^2$ ($k = 1.0\,\mathrm{N/m}$) | Isotropic 2D Quantum Harmonic Oscillator |
| `harmonicx` / `harmonicy` | $\frac{1}{2}k x^2$ or $\frac{1}{2}k y^2$ | 1D Parabolic Quantum Channel |
| `coulomb` | $-\frac{e^2}{4\pi\varepsilon_0\sqrt{r^2 + 0.01^2}}$ | Softened 2D Hydrogen / Coulomb Well |
| `coulombx` / `coulomby` | $-\frac{e^2}{4\pi\varepsilon_0\sqrt{x^2 + 0.01^2}}$ | 1D Coulomb Quantum Wire |
| `periodic` | $2.0[\cos(4\pi x) + \cos(4\pi y)]$ | 2D Periodic Crystal Lattice ($4 \times 4$ wells) |

---

## Installation & Usage

### 1. Clone and Install Dependencies
```bash
git clone https://github.com
cd 2D-Time-Independent-Schrodinger-Equation-solver
pip install -r requirements.txt
```

### 2. Interactive Mode
Run the solver without flags to enter a preset or custom potential at the prompt:
```bash
python solver.py
```

### 3. Command-Line Interface (CLI)
```bash
# Solve 6 eigenstates of a 2D harmonic oscillator on a [-2 nm, 2 nm] grid and save the plot
python solver.py --potential harmonic --states 6 --grid 90 --range-nm 2.0 --save assets/harmonic.png

# Simulate a periodic crystal lattice with periodic boundary conditions
python solver.py --potential periodic --periodic --states 5 --save assets/periodic.png

# Define a custom circular quantum dot (0 eV inside r < 0.5 nm, 5 eV barrier outside)
python solver.py --potential "where(r < 0.5, 0, 5)" --states 5
```

| CLI Flag | Description | Default |
| :--- | :--- | :--- |
| `-p, --potential` | Preset name or custom formula in $\mathrm{eV}$ | Interactive prompt |
| `-n, --states` | Number of lowest eigenstates to compute | `5` |
| `-g, --grid` | Spatial grid resolution ($N \times N$) | `80` |
| `--range-nm` | Half-width $L/2$ of the simulation box in $\mathrm{nm}$ | `1.0` ($[-1, 1]\,\mathrm{nm}$) |
| `--periodic` | Enable periodic (wrap-around) boundary conditions | `False` |
| `--save` | File path to export high-DPI summary PNG | `None` |
| `--no-show` | Suppress interactive Matplotlib window | `False` |

---

## Analytical Verification (`pytest`)

Numerical accuracy is continuously verified via GitHub Actions against exact analytical quantum mechanics solutions:
* **Wavefunction Normalization:** Confirms $\iint |\psi(x,y)|^2\,dx\,dy = 1$ across all eigenstates.
* **2D Infinite Square Well:** Benchmarks energy levels against $E_{n_x, n_y} = \frac{\hbar^2\pi^2}{2m_e L^2}(n_x^2 + n_y^2)$ within $<1\%$ relative error.
* **2D Harmonic Oscillator Degeneracy:** Verifies the exact $1 : 2 : 3$ energy level degeneracy ($E_n = \hbar\omega(n_x + n_y + 1)$).
* **Periodic Boundary Ground State:** Confirms $E_0 = 0\,\mathrm{eV}$ for a free particle on a periodic torus.

Run the test suite locally:
```bash
pytest test_solver.py -v
```
