<a href="https://doi.org/10.5281/zenodo.22239411"><img src="https://zenodo.org/badge/966277032.svg" alt="DOI"></a>

# Proximal Galerkin method for the isometry constraint

The code is written in [Firedrake](https://www.firedrakeproject.org). It minimizes the bending energy of a plate, discretized with an interior penalty method, under the constraint that the deformation is an isometry at the barycenter of each cell.

`proximal_galerkin.py` contains the discrete energy (class `Plate`) and the proximal Galerkin method (class `ProximalGalerkin`). In each iteration, the method

- evaluates the multiplier term at the midpoint of the old and the new gradient,
- solves the nonlinear problem with a retracted Newton's method, whose iterates all satisfy the constraint, until the residual is a fraction of the proximal term,
- halves the step size if Newton's method does not converge or if a geodesic is longer than $\pi/2$; the next iteration starts again with the maximal step size.

## Numerical tests

Run each script in its folder. The logs are written to csv files, with one line per iteration.

| Test | Command |
| --- | --- |
| Vertical load, proximal Galerkin | `cd vertical_load; python PPG.py N load` with `N` = 10, 20, 40, 60 and `load` = 2.5e-2 or 1 |
| Vertical load, gradient flow | `cd vertical_load; python gradient_flow.py N load` |
| Buckling of a strip | `cd buckling; gmsh -2 -format msh41 mesh.geo; python PPG.py` |

`vertical_load/read.py FILE.h5` writes a computed deformation to a vtk file. The folders `old` contain earlier versions of the scripts.
