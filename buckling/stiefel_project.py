from firedrake import *
from firedrake.petsc import PETSc
from firedrake.output import VTKFile
import sys
sys.path.append('../')
from expm import expm2
from expm3_fix import expm3


#Import mesh
mesh = Mesh('mesh.msh', name='mesh')

#Mesh size
h_func = Function(FunctionSpace(mesh, "DG", 0)).interpolate(CellDiameter(mesh))
hmax = h_func.dat.data.max()
PETSc.Sys.Print('Mesh size: %.3e' % hmax)


#FEM spaces
V = VectorFunctionSpace(mesh, 'DG', 2, dim=3)
W = TensorFunctionSpace(mesh, 'DG', 0, shape=(3,2)) #Tangent vector
X = TensorFunctionSpace(mesh, 'DG', 0, symmetry=True) #Lagrange multiplier 
Z = V * W * X
PETSc.Sys.Print('Nb dof: %i' % Z.dim())
PETSc.Sys.Print('Nb cells: %i' % (W.dim()/6))

#Initial guess
x = SpatialCoordinate(mesh)
y0 = as_vector((x[0], x[1], 0)) #Initial guess in the Stiefel manifold

#Solutions
sol = Function(Z, name='solution')
sol.sub(0).interpolate(y0) #Put initial guess in the function
y_prev = Function(V) #Stores previous deformation
y_prev.interpolate(y0)

#Bilinear form
y,mu,gamma = split(sol)
w,v,zeta = TestFunctions(Z)
F = inner(grad(grad(y)), grad(grad(w))) * dx

#Penalty term for jumps
h = CellDiameter(mesh)
pen_1 = 1e2 #1e4 #11e2
pen_0 = 1e2 #1e4 #5e3
F += pen_1 / avg(h) * inner(jump(grad(y)), jump(grad(w))) * dS
F += pen_0 / avg(h)**3 * inner(jump(y), jump(w)) * dS #for DG

#Symmetry and penalty terms for nonconformity
n = FacetNormal(mesh)
F -= inner(avg(dot(grad(grad(y)), n)), jump(grad(w))) * dS
F -= inner(avg(dot(grad(grad(w)), n)), jump(grad(y))) * dS #symmetry term
F += inner(avg(dot(grad(div(grad(y))), n)), jump(w)) * dS #Term for higher-order
F += inner(avg(dot(grad(div(grad(w))), n)), jump(y)) * dS #symmetry term

#Volume load
f = Constant((0, 0, 1e-2)) #1e-2 #1e-5
F += -inner(f, w) * dx

#Dirichlet boundary conditions
alpha = 1e-4 #1e-4
yD = as_vector((x[0]-sign(x[0])*alpha*1.4, x[1], 0))

#Imposing weakly the Dirichlet BC
F -= pen_0 / h**3 * inner(yD, w) * ds(1)
F += pen_0 / h**3 * inner(y, w) * ds(1)

#Imposing weakly the normal gradient
Phi = Constant(((1, 0), (0, 1), (0, 0)))
F += -pen_1 / h * inner(dot(grad(w), n), dot(Phi,n)) * ds(1)
F += pen_1 / h * inner(dot(grad(y), n), dot(grad(w),n)) * ds(1)

#Adding a symmetric Nitsche penalty since space does not verify the BC
F += -inner(dot(grad(grad(y)), n), grad(w)) * ds(1)
F += -inner(dot(grad(grad(w)), n), grad(y)) * ds(1) #symmetry term
F += inner(dot(grad(grad(w)), n), Phi) * ds(1)

#Adding the term for the tangent direction
tau = hmax #time step
F += inner(mu, grad(w)) / tau * dx

#Adding the terms for the Lagrange multiplier
F += inner(gamma, dot(grad(w).T, grad(y_prev)) + dot(grad(y_prev).T, grad(w))) * dx(metadata={"quadrature_degree": 0})
F += inner(zeta, dot(mu.T, grad(y_prev)) + dot(grad(y_prev).T, mu)) * dx(metadata={"quadrature_degree": 0})

#Last line of the equation with the exponential of the Stiefel manifold
A = dot(grad(y_prev).T, mu)
Exp = expm3((dot(mu, grad(y_prev).T) - dot(grad(y_prev), mu.T)))
Exp = dot(Exp, grad(y_prev))
F += inner(grad(y) - dot(Exp, expm2(-A)), v) * dx(metadata={"quadrature_degree": 0}) #0

#Solving
solve(F == 0, sol, solver_parameters=parameters)

#Computing isometry defect
defect = dot(grad(sol.sub(0)).T, grad(sol.sub(0))) - Identity(2)
Norm = sqrt(inner(defect, defect))
DG = FunctionSpace(mesh, 'DG', 0)
Defect = Function(DG)
Defect.interpolate(Norm)
D = Defect.dat.data_ro.max()
PETSc.Sys.Print('D_h(y_h): %.3e' % D)

#Projection onto the Tangent Space to the Stiefel manifold
def projection(U, W):
    aux = dot(U.T, W)
    return W - dot(U, sym(aux))

y0 = as_vector((x[0], x[1], 0))

#Computing the projection
W = TensorFunctionSpace(mesh, 'DG', 0, shape=(3,2))
mu = Function(W)
mu.interpolate(projection(grad(y_prev), sol.sub(1)))
A = dot(grad(y_prev).T, mu)
Exp = expm3((dot(mu, grad(y_prev).T) - dot(grad(y_prev), mu.T)))
Exp = dot(Exp, grad(y_prev))

#Compute new iso defect
defect = dot(Exp.T, Exp) - Identity(2)
Norm = sqrt(inner(defect, defect))
Defect.interpolate(Norm)
D = Defect.dat.data_ro.max()
PETSc.Sys.Print('D_h(y_h): %.3e' % D)
