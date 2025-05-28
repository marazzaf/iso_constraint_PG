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
X = TensorFunctionSpace(mesh, 'DG', 0) #Lagrange multiplier 
Z = V * W * X
PETSc.Sys.Print('Nb dof: %i' % Z.dim())

#Initial guess
x = SpatialCoordinate(mesh)
y0 = as_vector((x[0], x[1], 0)) #Initial guess in the Stiefel manifold

#Solutions
sol = Function(Z, name='solution')
sol.sub(0).interpolate(y0) #Put initial guess in the function

#Bilinear form
y,lmbda,mu = split(sol)
w,v,zeta = TestFunctions(Z)
F = inner(grad(grad(y)), grad(grad(w))) * dx

#Penalty term for gradients
h = CellDiameter(mesh)
pen = 1100
F += pen / avg(h) * inner(jump(grad(y)), jump(grad(w))) * dS

#Symmetry and penalty terms for nonconformity
n = FacetNormal(mesh)
F += -inner(dot(avg(grad(grad(y))), n('+')), jump(grad(w))) * dS
F += -inner(dot(avg(grad(grad(w))), n('+')), jump(grad(y))) * dS #symmetry term

#Volume load
f = Constant((0, 0, 2.5e-2))
F += -inner(f, w) * dx

#Dirichlet boundary conditions
g = as_vector((x[0], x[1], 0))
bcs = [DirichletBC(Z.sub(0), g, 1), DirichletBC(Z.sub(0), g, 3)]

#Imposing weakly the normal gradient
Phi = Constant(((1, 0), (0, 1), (0, 0)))
F += -pen / h * inner(dot(grad(w), n), dot(Phi,n)) * (ds(1) + ds(3))
F += pen / h * inner(dot(grad(y), n), dot(grad(w),n)) * (ds(1) + ds(3))

#Adding a symmetric Nitsche penalty since space does not verify the BC
F += -inner(dot(grad(grad(y)), n), grad(w)) * (ds(1) + ds(3))
F += -inner(dot(grad(grad(w)), n), grad(y)) * (ds(1) + ds(3)) #symmetry term
F += inner(dot(grad(grad(w)), n), Phi) * (ds(1) + ds(3))

#Stiefled manifold cannonical metric
def g(U,D,Dt):
    aux = Identity(3) - .5 * dot(U, U.T)
    aux = dot(aux, Dt)
    return tr(dot(D.T, aux))

#Coding the rhs for the LVPP
F += g(grad(y_prev), lmbda, grad(w)) * dx
