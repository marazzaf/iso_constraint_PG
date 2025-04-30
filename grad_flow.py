from firedrake import *
from firedrake.petsc import PETSc
from firedrake.output import VTKFile
import sys
from scipy.special import factorial
from expm import expm

#For performance
parameters["form_compiler"]["quadrature_degree"] = 5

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
W = TensorFunctionSpace(mesh, 'CG', 1, shape=(3,2))
X = TensorFunctionSpace(mesh, 'DG', 0, shape=(3,2))
Z = W * X
PETSc.Sys.Print('Nb dof def: %i' % V.dim())
PETSc.Sys.Print('Nb dof direction: %i' % Z.dim())

#Initial guess
x = SpatialCoordinate(mesh)
y0 = as_vector((x[0], x[1], 0)) #Initial guess in the Stiefel manifold

#Solutions
y = Function(V, name='deformation')
y.interpolate(y0) #Put initial guess in the function
dire = Function(Z, name='direction')
lmbda = dire.sub(0)

#Stiefled manifold cannonical metric
def g(U,D,Dt):
    aux = Identity(3) - .5 * dot(U, U.T)
    aux = dot(aux, Dt)
    return tr(dot(D.T, aux))

#Bilinear form to compute the deformation
u = TrialFunction(V)
v = TestFunction(V)
a1 = inner(grad(u), grad(v))

#Penalty term for gradients
h = CellDiameter(mesh)
pen = 1100
a += pen / avg(h) * inner(jump(grad(u)), jump(grad(v))) * dS

#Dirichlet boundary conditions
g = as_vector((x[0], x[1], 0))
bcs = [DirichletBC(V, g, 1), DirichletBC(V, g, 3)]

#Linear form to compute the deformation
A = dot(grad(y).T, lmbda)
Exp = expm(-dot(dot(grad(y), A), grad(y).T) + dot(lmbda, grad(y).T) - dot(grad(y), lmbda.T))
L1 = inner(dot(Exp, grad(y)), grad(v)) * dx

#Imposing weakly the normal gradient
Phi = Constant(((1, 0), (0, 1), (0, 0)))
L1 += pen / h * inner(dot(grad(v), n), dot(Phi,n)) * (ds(1) + ds(3))
a1 += pen / h * inner(dot(grad(u), n), dot(grad(v),n)) * (ds(1) + ds(3))

#Adding a symmetric Nitsche penalty since space does not verify the BC
a1 -= inner(dot(grad(grad(u)), n), grad(v)) * (ds(1) + ds(3))
a1 -= inner(dot(grad(grad(v)), n), grad(u)) * (ds(1) + ds(3)) #symmetry term
L1 -= inner(dot(grad(grad(v)), n), Phi) * (ds(1) + ds(3))

##UPDATE AFTER THIS

#Bilinear form to compute the descent direction
y,lmbda = split(sol)
v,phi = TestFunctions(Z)
a2 = inner(grad(grad(y)), grad(grad(v))) * dx



#Symmetry and penalty terms for nonconformity
n = FacetNormal(mesh)
F += -inner(dot(avg(grad(grad(y))), n('+')), jump(grad(v))) * dS
F += -inner(dot(avg(grad(grad(v))), n('+')), jump(grad(y))) * dS #symmetry term

#Volume load
f = Constant((0, 0, 2.5e-2))
L1 = inner(f, v) * dx



#Coding the rhs for the LVPP
tau = hmax #time step
F += -inner(lmbda, grad(v)) / tau * dx


#Coding the second line of the system
F += inner(grad(y), phi) * dx

##Test with exp of the projection
y_prev = Function(V)
y_prev.interpolate(y0)
proj = projection(grad(y_prev), -tau*lmbda)
A = dot(grad(y_prev).T, proj)
Exp = expm(-dot(dot(grad(y_prev), A), grad(y).T) + dot(proj, grad(y_prev).T) - dot(grad(y_prev), proj.T))
F += -inner(dot(Exp, grad(y_prev)), phi) * dx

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
    'pc_factor_mat_solver_type': 'mumps',
    'ksp_monitor': None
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

#Splitting results
y,lmbda = sol.sub(0),sol.sub(1)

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
