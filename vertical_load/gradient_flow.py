"""Vertical load on a square plate that is clamped on two sides (Section 6.2), solved with the discrete gradient flow of Bonito, Nochetto,
and Ntogkas (2021). The isometry constraint is linearized at the barycenters, and the discrete energy is the same as in PPG.py.

usage: python gradient_flow.py [N] [load] [tau] [pen_0] [pen_1]      (4 N^2 cells; default: tau = h)
"""
import sys
sys.path.append('../')
from proximal_galerkin import *

H = 4
N = int(sys.argv[1]) if len(sys.argv) > 1 else 10 #10 #20 #40 #60
load = float(sys.argv[2]) if len(sys.argv) > 2 else 1 #2.5e-2 #1
tau = float(sys.argv[3]) if len(sys.argv) > 3 else H / N #time step
pen_0 = float(sys.argv[4]) if len(sys.argv) > 4 else 1e2 #5e3
pen_1 = float(sys.argv[5]) if len(sys.argv) > 5 else 1e2 #11e2
tol = 1e-4 #tol on energy variation
max_it = 1000

#Square domain
mesh = RectangleMesh(N, N, H, H, diagonal='crossed', name='mesh')
x = SpatialCoordinate(mesh)
n = FacetNormal(mesh)

#Clamped on the sides x_1 = 0 and x_2 = 0
y0 = as_vector((x[0], x[1], 0))
plate = Plate(mesh, clamped=(1, 3), yD=y0, GD=as_vector((n[0], n[1], 0)), f=Constant((0, 0, load)), pen_0=pen_0, pen_1=pen_1)

#FEM space
V = plate.V
W = TensorFunctionSpace(mesh, 'DG', 0, symmetry=True)
Q = FunctionSpace(mesh, 'DG', 0)
Z = V * W
PETSc.Sys.Print('Nb dof: %i' % Z.dim())
PETSc.Sys.Print('Nb cells: %i' % Q.dim())

#Initial guess
y = Function(V, name='sol').interpolate(y0)

#Linear problem for the increment dy, with the multiplier lmbda for the linearized isometry constraint
dy, lmbda = TrialFunctions(Z)
w, mu = TestFunctions(Z)
a = plate.a_h(dy, w) + Constant(1 / tau) * plate.H2h(dy, w)
a += l_h(grad(y), grad(w), lmbda) * dx0 + l_h(grad(y), grad(dy), mu) * dx0
L = -derivative(plate.energy(y), y, w)
sol = Function(Z)
solver = LinearVariationalSolver(LinearVariationalProblem(a, L, sol, constant_jacobian=False), solver_parameters=MUMPS)

#Energy and isometry defect
energy = plate.energy(y)
defect = dot(grad(y).T, grad(y)) - Identity(2)

#Loop for the gradient flow
E = assemble(energy)
log = []
for i in range(1, max_it + 1):
    solver.solve()
    y.assign(y + sol.subfunctions[0])
    E_prev = E
    E = assemble(energy)
    D = maximum(sqrt(inner(defect, defect)), Q)
    error = abs(E - E_prev) / tau
    PETSc.Sys.Print('Iteration %i: E_h %.6e, |dE_h|/tau %.2e, D_h %.3e' % (i, E, error, D))
    log.append({'iteration': i, 'tau': tau, 'energy': E, 'energy_error': error, 'defect': D})
    if error < tol:
        break

#Save results
name = 'gradient_flow_N%i_f%g_tau%.3g_pen%g_%g' % (N, load, tau, pen_0, pen_1)
save_log(log, name + '.csv')
with CheckpointFile(name + '.h5', 'w') as afile:
    afile.save_mesh(mesh)
    afile.save_function(y)
