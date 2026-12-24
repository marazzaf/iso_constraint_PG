"""Buckling of a strip (Section 6.3), solved with Algorithm 1 and a continuation method for the boundary conditions.

usage: python PPG.py [load] [tau_max] [delta_t] [restart]

If restart is given, the computation continues from this pseudo-time step (a multiple of 50 for delta_t = 1e-3), which is read from sol.h5.

The mesh is created with: gmsh -2 -format msh41 mesh.geo      (version 4.13.1 gives 3,740 cells)
"""
import sys
sys.path.append('../')
from proximal_galerkin import *

load = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-5
tau_max = float(sys.argv[2]) if len(sys.argv) > 2 else None #maximal step size; default: mesh size
delta_t = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3 #pseudo-time step
restart = int(sys.argv[4]) if len(sys.argv) > 4 else 0 #first pseudo-time step is restart + 1
tol = 1e-3 #tol on energy variation

#Import mesh
if restart:
    with CheckpointFile('sol.h5', 'r') as afile:
        mesh = afile.load_mesh('mesh')
        y_restart = afile.load_function(mesh, 'sol', idx=restart)
else:
    mesh = Mesh('mesh.msh', name='mesh')
x = SpatialCoordinate(mesh)
n = FacetNormal(mesh)

#Mesh size
hmax = maximum(CellDiameter(mesh), FunctionSpace(mesh, 'DG', 0))
PETSc.Sys.Print('Mesh size: %.3e' % hmax)
if tau_max is None:
    tau_max = hmax

#Clamped on the sides x_1 = -2 and x_1 = 2, which move towards each other
t = Constant(0) #pseudo-time
yD = as_vector((x[0] - sign(x[0]) * t * 1.4, x[1], 0))
plate = Plate(mesh, clamped=(1,), yD=yD, GD=as_vector((n[0], n[1], 0)), f=Constant((0, 0, load)))

#Initial guess
y = Function(plate.V, name='sol').interpolate(as_vector((x[0], x[1], 0)))
if restart:
    y.assign(y_restart)

#Continuation
method = ProximalGalerkin(plate, y, tau_max)
PETSc.Sys.Print('Nb dof: %i' % method.nb_dof)
PETSc.Sys.Print('Nb cells: %i' % method.nb_cells)
nb_steps = round(1 / delta_t)
log = []
if not restart:
    with CheckpointFile('sol.h5', 'w') as afile:
        afile.save_mesh(mesh)
for it in range(restart + 1, nb_steps + 1):
    t.assign(it * delta_t)
    PETSc.Sys.Print('t: %.3e' % float(t))
    log_t = []
    method.solve(tol, log=log_t)
    log += [dict(t=float(t), **row) for row in log_t]
    save_log(log, 'PPG_f%g_tau%.3g_dt%g%s.csv' % (load, tau_max, delta_t, '_from%i' % restart if restart else ''))

    #Write result
    if it % max(1, nb_steps // 20) == 0:
        with CheckpointFile('sol.h5', 'a') as afile:
            afile.save_function(y, idx=it)
