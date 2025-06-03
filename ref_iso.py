from firedrake import *
from firedrake.petsc import PETSc
from firedrake.output import VTKFile
import sys

#Square domain
N = 50
H = 4
mesh = RectangleMesh(N, N, H, H, diagonal='crossed', name='mesh')

#Mesh size
h_func = Function(FunctionSpace(mesh, "DG", 0)).interpolate(CellDiameter(mesh))
hmax = h_func.dat.data.max()

#FEM space
V = VectorFunctionSpace(mesh, 'DG', 2, dim=3)
W = TensorFunctionSpace(mesh, 'DG', 0, symmetry=True)
Z = V * W
PETSc.Sys.Print('Nb dof: %i' % Z.dim())

#Dirichlet boundary conditions
x = SpatialCoordinate(mesh)
g = as_vector((x[0], x[1], 0))
#bcs = [DirichletBC(Z.sub(0), g, 1), DirichletBC(Z.sub(0), g, 3)]

#Solution
sol = Function(Z, name='sol')
sol.sub(0).interpolate(g) #Storing initial guess
phi,Lag = split(sol)

#Bilinear form
y,lmbda = TrialFunctions(Z)
w,mu = TestFunctions(Z)
a = inner(grad(grad(y)), grad(grad(w))) * dx

#Gradient flow for isometry constraint
tau = hmax #time step
h = CellDiameter(mesh)
a += inner(grad(grad(y)), grad(grad(w))) / tau * dx #for H^2_h norm
a += inner(jump(grad(y)), jump(grad(w))) / avg(h) / tau * dS #for H^2_h norm
a += inner(jump(y), jump(w))/ avg(h)**3 / tau * dS #for H^2_h norm

#Penalty term for gradients
pen_0 = 5e3
pen_1 = 1100
a += pen_1 / avg(h) * inner(jump(grad(y)), jump(grad(w))) * dS
a += pen_0 / avg(h)**3 * inner(jump(y), jump(w)) * dS #for DG

#Adding the isometry constraint.
a += inner(lmbda, dot(grad(phi).T, grad(w)) + dot(grad(w).T, grad(phi))) * dx
a += inner(mu, dot(grad(phi).T, grad(y)) + dot(grad(y).T, grad(phi))) * dx

#Symmetry and consistency terms for nonconformity
n = FacetNormal(mesh)
a += -inner(avg(dot(grad(grad(y)), n)), jump(grad(w))) * dS
a += -inner(avg(dot(grad(grad(w)), n)), jump(grad(y))) * dS #symmetry term

#Imposing weakly the Homogeneous Dirichlet BC
a += pen_0 / h**3 * inner(y, w) * (ds(1) + ds(3))

#Imposing weakly the normal gradient
a += pen_1 / h * inner(dot(grad(y), n), dot(grad(w),n)) * (ds(1) + ds(3))

#RHS
#Volume load
f = Constant((0, 0, 2.5e-2))
L = inner(f, w) * dx

#Other terms
L -= inner(grad(grad(phi)), grad(grad(w))) * dx
L += inner(avg(dot(grad(grad(phi)), n)), jump(grad(w))) * dS
L += inner(avg(dot(grad(grad(w)), n)), jump(grad(phi))) * dS #symmetry term
L -= pen_1 / avg(h) * inner(jump(grad(phi)), jump(grad(w))) * dS
L -=  pen_0 / avg(h)**3 * inner(jump(phi), jump(w)) * dS

#Function to update the results
delta_sol = Function(Z)

#Solver parameters
parameters = {'ksp_type': 'preonly', 'pc_type': 'lu', "pc_factor_mat_solver_type": "mumps"}#, 'ksp_monitor': None}

#Loop for the gradient flow
tol = 1e-4
max_iter = 1000
test = 1
i = 1
while test > tol and i < max_iter:
    PETSc.Sys.Print('Iteration %i' % i)
    solve(a == L, delta_sol, solver_parameters = parameters)
    i += 1

    #Update
    error = norm(delta_sol.sub(0), 'l2')
    PETSc.Sys.Print('  Error: %.3e' % error)
    sol.sub(0).assign(sol.sub(0) + delta_sol.sub(0))

    #Getting results
    y = sol.sub(0)

    #Computing isometry defect
    defect = dot(grad(y).T, grad(y)) - Identity(2)
    D = norm(defect, 'l1')
    PETSc.Sys.Print('  Iso defect: %.3e' % D)

    #Computing total energy
    en = .5 * inner(grad(grad(y)), grad(grad(y))) * dx - inner(f, y) * dx
    E = assemble(en)
    PETSc.Sys.Print('  Total energy: %.3e' % E)

    #Writing solution
    file = VTKFile('sol_gf.pvd')
    file.write(y)

    with CheckpointFile("sol_gf.h5", 'w') as afile:
        afile.save_mesh(mesh)
        afile.save_function(sol)
