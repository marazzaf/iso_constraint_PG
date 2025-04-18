from firedrake import *
from firedrake.petsc import PETSc
from firedrake.output import VTKFile
import sys
from scipy.special import factorial

#For performance
parameters["form_compiler"]["quadrature_degree"] = 5
k_exp = 10 #Seem good enough

##Loading mesh and initial guess for the deformation
#with CheckpointFile("deformation.h5", 'r') as afile:
#    mesh = afile.load_mesh("mesh")
#    y0 = afile.load_function(mesh, "deformation")

#Square domain
N = 50
H = 4
mesh = RectangleMesh(N, N, H, H, diagonal='crossed', name='mesh')

#Mesh size
h_func = Function(FunctionSpace(mesh, "DG", 0)).interpolate(CellDiameter(mesh))
hmax = h_func.dat.data.max()

#FEM spaces
V = VectorFunctionSpace(mesh, 'CG', 2, dim=3)
W = VectorFunctionSpace(mesh, 'RT', 1, dim=3)
Z = V * W
PETSc.Sys.Print('Nb dof: %i' % Z.dim())

#Initial guess
x = SpatialCoordinate(mesh)
y0 = as_vector((x[0], x[1], 0)) #Initial guess in the Stiefel manifold

#Solution
sol = Function(Z, name='solution')
sol.sub(0).interpolate(y0) #Put initial guess in the function

#Bilinear form
y,psi = split(sol)
v,phi = TestFunctions(Z)
F = inner(grad(grad(y)), grad(grad(v))) * dx

#Penalty term for gradients
h = CellDiameter(mesh)
pen = 1100
F += pen / avg(h) * inner(jump(grad(y)), jump(grad(v))) * dS

#Symmetry and penalty terms for nonconformity
n = FacetNormal(mesh)
F += -inner(dot(avg(grad(grad(y))), n('+')), jump(grad(v))) * dS
F += -inner(dot(avg(grad(grad(v))), n('+')), jump(grad(y))) * dS #symmetry term

#Volume load
f = Constant((0, 0, 2.5e-2))
F += -inner(f, v) * dx

#Dirichlet boundary conditions
g = as_vector((x[0], x[1], 0))
bcs = [DirichletBC(Z.sub(0), g, 1), DirichletBC(Z.sub(0), g, 3)]

#Imposing weakly the normal gradient
Phi = Constant(((1, 0), (0, 1), (0, 0)))
F += -pen / h * inner(dot(grad(v), n), dot(Phi,n)) * (ds(1) + ds(3))
F += pen / h * inner(dot(grad(y), n), dot(grad(v),n)) * (ds(1) + ds(3))

#Adding a symmetric Nitsche penalty since space does not verify the BC
F += -inner(dot(grad(grad(y)), n), grad(v)) * (ds(1) + ds(3))
F += -inner(dot(grad(grad(v)), n), grad(y)) * (ds(1) + ds(3)) #symmetry term
F += inner(dot(grad(grad(v)), n), Phi) * (ds(1) + ds(3))

#Coding the rhs for the LVPP
tau = hmax #time step
psi_prev = Function(W)
F += inner(div(psi), v) / tau * dx
F += -inner(div(psi_prev), v) / tau * dx

def mat_exp(X, k):
    res = Identity(3)
    aux = Identity(3)
    for i in range(k):
        aux = dot(X, aux)
        res += aux / factorial(i+1)
    return res

def projection(U, W):
    aux = dot(U.T, W)
    return W - dot(U, sym(aux))

##Test
#mat = Identity(3)
#test = mat_exp(mat, k_exp)
#VV = TensorFunctionSpace(mesh, "DG", 0, shape=(3,3))
#func = Function(VV)
#func.interpolate(test)
#print(func.at((.5,.5)))
#print(exp(1))
#sys.exit()

#Coding the second line of the system
F += inner(grad(y), phi) * dx

##Old version
#A = dot(grad(y).T, psi)
#Exp = mat_exp(-dot(dot(grad(y), A), grad(y).T) + dot(psi, grad(y).T) - dot(grad(y), psi.T), k_exp)
#F += -inner(dot(Exp, grad(y)), phi) * dx

#Test with exp at the origin
proj = projection(grad(y0), psi)
A = dot(grad(y0).T, proj)
Exp = mat_exp(-dot(dot(grad(y0), A), grad(y0).T) + dot(proj, grad(y0).T) - dot(grad(y0), proj.T), k_exp)
F += -inner(dot(Exp, grad(y0)), phi) * dx

##Test with exp of the projection
y_prev = Function(V)
y_prev.interpolate(y0)
#proj = projection(grad(y_prev), psi)
#A = dot(grad(y_prev).T, proj)
#Exp = mat_exp(-dot(dot(grad(y_prev), A), grad(y).T) + dot(proj, grad(y_prev).T) - dot(grad(y_prev), proj.T), k_exp)
#F += -inner(dot(Exp, grad(y_prev)), phi) * dx

#Nonlinear problem
problem = NonlinearVariationalProblem(F, sol)

##Nullspace
#v_basis = VectorSpaceBasis(constant=True)
#nullspace = MixedVectorSpaceBasis(Z, [Z.sub(0), v_basis])

#Solver parameters
#'ksp_type': 'preonly', "pc_type": "lu", 'pc_factor_mat_solver_type': 'mumps',
#nullspace=nullspace
solver = NonlinearVariationalSolver(problem, solver_parameters={
    "snes_monitor": None,
    "snes_type": "newtonls",
    "ksp_type": "preonly",
    "pc_type": "lu",
    'pc_factor_mat_solver_type': 'mumps'
    #'ksp_monitor': None
})



#Iterative solve
error = 1e3
eps = 1e-4
i = 0
while error > eps:
    #One more iteration
    i += 1
    PETSc.Sys.Print('Iteration: %i' % i)
    
    #Solving
    solver.solve()

    #Computing error (H^2_h norm?)
    error = norm(sol.sub(0) - y_prev, 'h20')
    PETSc.Sys.Print('  Error: %.3e' % error)
    y_prev.assign(sol.sub(0))
    psi_prev.assign(sol.sub(1))

#Splitting results
y,psi = sol.sub(0),sol.sub(1)

#Computing isometry defect
defect = dot(grad(y).T, grad(y)) - Identity(2)
D = norm(defect, 'l1')
PETSc.Sys.Print('Iso defect: %.3e' % D)

#Computing total energy
en = .5 * inner(grad(grad(y)), grad(grad(y))) * dx - inner(f, y) * dx
E = assemble(en)
PETSc.Sys.Print('Total energy: %.3e' % E)

#Writing solution
file = VTKFile('sol.pvd')
file.write(y)
