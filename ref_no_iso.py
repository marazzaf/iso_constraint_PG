from firedrake import *
from firedrake.petsc import PETSc
from firedrake.output import VTKFile
import sys

#Square domain
N = 50
H = 4
mesh = RectangleMesh(N, N, H, H, diagonal='crossed', name='mesh')

#FEM space
V = VectorFunctionSpace(mesh, 'CG', 2, dim=3)
PETSc.Sys.Print('Nb dof: %i' % V.dim())

#Bilinear form
u = TrialFunction(V)
v = TestFunction(V)
a = inner(grad(grad(u)), grad(grad(v))) * dx

#Penalty term for gradients
h = CellDiameter(mesh)
pen = 1100
a += pen / avg(h) * inner(jump(grad(u)), jump(grad(v))) * dS

#Symmetry and penalty terms for nonconformity
n = FacetNormal(mesh)
a += -inner(dot(avg(grad(grad(u))), n('+')), jump(grad(v))) * dS
a += -inner(dot(avg(grad(grad(v))), n('+')), jump(grad(u))) * dS #symmetry term

#Volume load
f = Constant((0, 0, 2.5e-2))
L = inner(f, v) * dx

#Dirichlet boundary conditions
x = SpatialCoordinate(mesh)
g = as_vector((x[0], x[1], 0))
bcs = [DirichletBC(V, g, 1), DirichletBC(V, g, 3)]

#Imposing weakly the normal gradient
Phi = Constant(((1, 0), (0, 1), (0, 0)))
L += pen / h * inner(dot(grad(v), n), dot(Phi,n)) * (ds(2) + ds(4))
a += pen / h * inner(dot(grad(u), n), dot(grad(v),n)) * (ds(2) + ds(4))

#Adding a symmetric Nitsche penalty since space does not verify the BC
a += -inner(dot(grad(grad(u)), n), grad(v)) * (ds(2) + ds(4))
a += -inner(dot(grad(grad(v)), n), grad(u)) * (ds(2) + ds(4)) #symmetry term
L += -inner(dot(grad(grad(v)), n), Phi) * (ds(2) + ds(4))

#Solving
y = Function(V, name='deformation')
params = {'ksp_type': 'preonly', "pc_type": "lu", 'pc_factor_mat_solver_type': 'mumps'}
solve(a == L, y, bcs=bcs, solver_parameters=params)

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

#Save results
with CheckpointFile("deformation.h5", 'w') as afile:
    afile.save_mesh(mesh)  # optional
    afile.save_function(y)
