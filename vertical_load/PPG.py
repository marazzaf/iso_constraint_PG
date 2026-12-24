"""Vertical load on a square plate that is clamped on two sides (Section 6.2), solved with Algorithm 1.

usage: python PPG.py [N] [load] [tau_max]      (4 N^2 cells)
"""
import sys
sys.path.append('../')
from proximal_galerkin import *

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10 #10 #20 #40 #60
load = float(sys.argv[2]) if len(sys.argv) > 2 else 1 #2.5e-2 #1
tau_max = float(sys.argv[3]) if len(sys.argv) > 3 else 10 #maximal step size
tol = 1e-4 #tol on energy variation

#Square domain
H = 4
mesh = RectangleMesh(N, N, H, H, diagonal='crossed', name='mesh')
x = SpatialCoordinate(mesh)
n = FacetNormal(mesh)

#Clamped on the sides x_1 = 0 and x_2 = 0
y0 = as_vector((x[0], x[1], 0))
plate = Plate(mesh, clamped=(1, 3), yD=y0, GD=as_vector((n[0], n[1], 0)), f=Constant((0, 0, load)))

#Initial guess
y = Function(plate.V, name='sol').interpolate(y0)

#Iterative solve
method = ProximalGalerkin(plate, y, tau_max)
PETSc.Sys.Print('Nb dof: %i' % method.nb_dof)
PETSc.Sys.Print('Nb cells: %i' % method.nb_cells)
log = []
method.solve(tol, log=log)
total = {key: sum(row[key] for row in log) for key in ('newton', 'rejected', 'newton_rejected')}
PETSc.Sys.Print('Total nb iterations: %i, subiterations: %i' % (len(log), total['newton']))
PETSc.Sys.Print('Rejected step sizes: %i, with %i more subiterations' % (total['rejected'], total['newton_rejected']))

#Save results
name = 'PPG_N%i_f%g_tau%g' % (N, load, tau_max)
save_log(log, name + '.csv')
with CheckpointFile(name + '.h5', 'w') as afile:
    afile.save_mesh(mesh)
    afile.save_function(y)
