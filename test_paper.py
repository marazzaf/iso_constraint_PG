from firedrake import *
from firedrake.petsc import PETSc
from firedrake.output import VTKFile
import sys
from scipy.special import factorial
from expm import expm

#For performance
parameters["form_compiler"]["quadrature_degree"] = 10

##Loading mesh and initial guess for the deformation
#with CheckpointFile("deformation.h5", 'r') as afile:
#    mesh = afile.load_mesh("mesh")
#    y0 = afile.load_function(mesh, "deformation")

#Square domain
N = 100
mesh = UnitSquareMesh(N, N, diagonal='crossed', name='mesh')

#Mesh size
h_func = Function(FunctionSpace(mesh, "DG", 0)).interpolate(CellDiameter(mesh))
hmax = h_func.dat.data.max()

#FEM spaces
V = FunctionSpace(mesh, 'CG', 2)
W = VectorFunctionSpace(mesh, 'CG', 1)
Z = V * W
PETSc.Sys.Print('Nb dof: %i' % Z.dim())

#Solution
sol = Function(Z, name='solution')
#sol.sub(0).interpolate(y0) #Put initial guess in the function
psi_prev = Function(W)
u_prev = Function(V)

#Bilinear form
u,psi = split(sol)
v,w = TestFunctions(Z)
tau = 1 #hmax #time step #1?
F = tau * inner(grad(u), grad(v)) * dx
F += inner(psi, grad(v)) * dx

#Volume load
x = SpatialCoordinate(mesh)
f = 15*sin(pi*x[0])**2
F += -tau * inner(f, v) * dx

#Coding the rhs for the LVPP
F += -inner(psi_prev, grad(v)) * dx

#Dirichlet boundary conditions
zero = Constant(0)
bcs = [DirichletBC(Z.sub(0), zero, 1), DirichletBC(Z.sub(0), zero, 2), DirichletBC(Z.sub(0), zero, 3), DirichletBC(Z.sub(0), zero, 4)]


#Coding the second line of the system
F += inner(grad(u), w) * dx
phi = .1 + .2*x[0] + .4*x[1]
F += -inner(phi*psi/sqrt(1 + inner(psi, psi)), w) * dx

#Nonlinear problem
problem = NonlinearVariationalProblem(F, sol, bcs=bcs)

#Solver parameters
#'ksp_type': 'preonly', "pc_type": "lu", 'pc_factor_mat_solver_type': 'mumps',
#nullspace=nullspace
solver = NonlinearVariationalSolver(problem, solver_parameters={
    "snes_monitor": None,
    "snes_type": "newtonls",
    "ksp_type": "preonly",
    "pc_type": "lu",
    'pc_factor_mat_solver_type': 'mumps',
    #'ksp_monitor': None
})


#Iterative solve
error = 1e3
eps = 1e-5
i = 0
while error > eps:
    #One more iteration
    i += 1
    PETSc.Sys.Print('Iteration: %i' % i)
    
    #Solving
    solver.solve()

    #Computing error (H^2_h norm?)
    error = norm(sol.sub(0) - u_prev, 'l2')
    PETSc.Sys.Print('Error: %.3e' % error)
    u_prev.assign(sol.sub(0))
    psi_prev.assign(sol.sub(1))

#Splitting results
u,lmbda = sol.sub(0),sol.sub(1)

#Writing solution
WW = VectorFunctionSpace(mesh, 'CG', 1, dim=3)
res = Function(WW, name='result')
res.interpolate(as_vector((0, 0, u)))
file = VTKFile('test_paper_sol.pvd')
file.write(res)
