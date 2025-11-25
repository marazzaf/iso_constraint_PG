from firedrake import *
from firedrake.petsc import PETSc
from firedrake.output import VTKFile
import sys
from scipy.special import factorial
from expm3_fix import expm3
from expm import expm2
import numpy as np

#For performance
parameters["form_compiler"]["quadrature_degree"] = 10

#Square domain
N = 50
H = 4
mesh = RectangleMesh(N, N, H, H, diagonal='crossed', name='mesh')

#Mesh size
h_func = Function(FunctionSpace(mesh, "DG", 0)).interpolate(CellDiameter(mesh))
hmax = h_func.dat.data.max()
tau = hmax #time step

#FEM spaces
V = VectorFunctionSpace(mesh, 'DG', 2, dim=3) #DG 2
W = TensorFunctionSpace(mesh, 'CG', 1, shape=(3,2)) #DG 0 #CG 1
Z = V * W
PETSc.Sys.Print('Nb dof: %i' % Z.dim())

#Initial guess
x = SpatialCoordinate(mesh)
y0 = as_vector((x[0], x[1], 0)) #Initial guess in the Stiefel manifold
#y0 = as_vector((sin(x[0])*cos(x[1]), sin(x[0])*sin(x[1]), cos(x[1])))#Not flat initial guess

#Solution
sol = Function(Z, name='sol')
sol.sub(0).interpolate(y0) #Put initial guess in the function
y_prev = Function(V) #previous solution
y_prev.interpolate(y0)
out = Function(V, name='y') #For plots

#Projection onto the Stiefel manifold
def projection(U, W):
    aux = dot(U.T, W)
    return W - dot(U, sym(aux))

#Bilinear form
y,lmbda = split(sol)
w,v = TestFunctions(Z)
F = inner(grad(grad(y)), grad(grad(w))) * dx

#Penalty term for jumps
h = CellDiameter(mesh)
pen_1 = 11e2
pen_0 = 5e3
F += pen_1 / avg(h) * inner(jump(grad(y)), jump(grad(w))) * dS
F += pen_0 / avg(h)**3 * inner(jump(y), jump(w)) * dS #for DG

#Symmetry and penalty terms for nonconformity
n = FacetNormal(mesh)
F += -inner(avg(dot(grad(grad(y)), n)), jump(grad(w))) * dS
F += -inner(avg(dot(grad(grad(w)), n)), jump(grad(y))) * dS #symmetry term
F += -inner(avg(dot(grad(div(grad(y))), n)), jump(w)) * dS #Term for higher-order
F += -inner(avg(dot(grad(div(grad(w))), n)), jump(y)) * dS #symmetry term

#Volume load
f = Constant((0, 0, 2.5e-2)) #ref
#f = Constant((0, 0, 0)) #test
F += -inner(f, w) * dx

#Dirichlet boundary conditions
yD = as_vector((x[0], x[1], 0))
bcs = [DirichletBC(Z.sub(0), yD, 1), DirichletBC(Z.sub(0), yD, 3)]

#Imposing weakly the Dirichlet BC
F -= pen_0 / h**3 * inner(yD, w) * (ds(1) + ds(3))
F += pen_0 / h**3 * inner(y, w) * (ds(1) + ds(3))

#Imposing weakly the normal gradient
Phi = Constant(((1, 0), (0, 1), (0, 0)))
F += -pen_1 / h * inner(dot(grad(w), n), dot(Phi,n)) * (ds(1) + ds(3))
F += pen_1 / h * inner(dot(grad(y), n), dot(grad(w),n)) * (ds(1) + ds(3))

#Adding a symmetric Nitsche penalty since space does not verify the BC
F += -inner(dot(grad(grad(y)), n), grad(w)) * (ds(1) + ds(3))
F += -inner(dot(grad(grad(w)), n), grad(y)) * (ds(1) + ds(3)) #symmetry term
F += inner(dot(grad(grad(w)), n), Phi) * (ds(1) + ds(3))

#Coding the first line for the search direction
#proj1 = projection(grad(y_prev), lmbda)
#proj1 = lmbda
#F += inner(proj1, grad(w)) * dx #test
proj1 = projection(grad(y_prev), grad(w))
F += inner(proj1, lmbda) * dx #test


#Coding the second line of the system
F += inner(grad(y), v) * dx

#Exp of the projection
proj = tau * projection(grad(y_prev), lmbda)
A = dot(grad(y_prev).T, proj)
Exp = expm3(dot(proj, grad(y_prev).T) - dot(grad(y_prev), proj.T))
Exp = dot(Exp, grad(y_prev))
Exp = dot(Exp, expm2(-A))
F -= inner(Exp, v) * dx

#Nonlinear problem
problem = NonlinearVariationalProblem(F, sol, bcs=bcs)

##Nullspace
#v_basis = VectorSpaceBasis(constant=True)
#nullspace = MixedVectorSpaceBasis(Z, [Z.sub(0), v_basis])

#Solver parameters
#'ksp_type': 'preonly', "pc_type": "lu", 'pc_factor_mat_solver_type': 'mumps',
#nullspace=nullspace
solver = NonlinearVariationalSolver(problem, solver_parameters={
    'ksp_rtol': 1e-8,
    "snes_monitor": None,
    "snes_type": "newtonls",
    #"snes_linesearch_type": "l2",
    #'snes_view': None,
    'snes_rtol': 1e-5,
    #'snes_atol': 1e-5,
    #'snes_max_it': 10,
    #"ksp_type": "preonly",
    #"pc_type": "lu",
    #'pc_factor_mat_solver_type': 'mumps',
    #'ksp_monitor': None,
    'snes_monitor_true_residual': None})
    #'snes_converged_reason': None,
    #"mat_mumps_icntl_11": 1})  # Enables reciprocal condition number estimation

#Iterative solve
error = 1e3
eps = 1e-5
i = 0
i_max = 500
file = VTKFile('sol_LVPP.pvd', 'w')
while error > eps and i < i_max:
    #One more iteration
    i += 1
    PETSc.Sys.Print('Iteration: %i' % i)
    
    #Solving
    solver.solve()

    #Computing projection of search direction
    search = Function(W, name='lambda proj')
    search.interpolate(projection(grad(y_prev), lmbda))
    
    #Computing error (H^2_h norm?)
    #error = norm(sol.sub(0) - y_prev, 'l2')
    error = norm(grad(grad(sol.sub(0) - y_prev)), 'l2')
    PETSc.Sys.Print('  Error: %.3e' % error)
    y_prev.assign(sol.sub(0))

    #Getting results
    y,lmbda = sol.sub(0),sol.sub(1)

    #Computing isometry defect
    defect = dot(grad(y).T, grad(y)) - Identity(2)
    D = norm(defect, 'l1')
    PETSc.Sys.Print('  Iso defect: %.3e' % D)

    #Computing total energy
    en = .5 * inner(grad(grad(y)), grad(grad(y))) * dx - inner(f, y) * dx
    E = assemble(en)
    PETSc.Sys.Print('  Total energy: %.3e\n' % E)

    #Writing solution
    out.interpolate(y - as_vector((x[0], x[1], 0)))
    file.write(out, search, time=i)
