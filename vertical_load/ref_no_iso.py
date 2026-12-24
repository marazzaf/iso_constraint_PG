from firedrake import *
from firedrake.petsc import PETSc
from firedrake.output import VTKFile
import sys

#Square domain
N = 60 #10 #20 #40 #60
H = 4
mesh = RectangleMesh(N, N, H, H, diagonal='crossed', name='mesh')

#FEM space
V = VectorFunctionSpace(mesh, 'DG', 2, dim=3)
PETSc.Sys.Print('Nb dof: %i' % V.dim())

#Bilinear form
u = TrialFunction(V)
v = TestFunction(V)
a = inner(grad(grad(u)), grad(grad(v))) * dx

#Penalty term for gradients
h = CellDiameter(mesh)
pen_0 = 1e2 #5e3
pen_1 = 1e2 #1100
a += pen_1 / avg(h) * inner(jump(grad(u)), jump(grad(v))) * dS
a += pen_0 / avg(h)**3 * inner(jump(u), jump(v)) * dS #for DG

#Symmetry and penalty terms for nonconformity
n = FacetNormal(mesh)
#a += -inner(dot(avg(grad(grad(u))), n('+')), jump(grad(v))) * dS
#a += -inner(dot(avg(grad(grad(v))), n('+')), jump(grad(u))) * dS #symmetry term
a += -inner(dot(avg(grad(grad(u))), n('+')), jump(grad(v))) * dS
a += -inner(dot(avg(grad(grad(v))), n('+')), jump(grad(u))) * dS #symmetry term

#Volume load
f = Constant((0, 0, 2.5e-2))
L = inner(f, v) * dx

#Dirichlet boundary conditions
x = SpatialCoordinate(mesh)
g = as_vector((x[0], x[1], 0))
bcs = [DirichletBC(V, g, 1), DirichletBC(V, g, 3)]

#Imposing weakly the Dirichlet BC
L += pen_0 / h**3 * inner(g, v) * (ds(1) + ds(3))
a += pen_0 / h**3 * inner(u, v) * (ds(1) + ds(3))

#Imposing weakly the normal gradient
Phi = Constant(((1, 0), (0, 1), (0, 0)))
L += pen_1 / h * inner(dot(grad(v), n), dot(Phi,n)) * (ds(1) + ds(3))
a += pen_1 / h * inner(dot(grad(u), n), dot(grad(v),n)) * (ds(1) + ds(3))

#Adding a symmetric Nitsche penalty since space does not verify the BC
a += -inner(dot(grad(grad(u)), n), grad(v)) * (ds(1) + ds(3))
a += -inner(dot(grad(grad(v)), n), grad(u)) * (ds(1) + ds(3)) #symmetry term
L += -inner(dot(grad(grad(v)), n), Phi) * (ds(1) + ds(3))

#Solving
y = Function(V, name='deformation')
params = {'ksp_type': 'preonly', "pc_type": "lu", 'pc_factor_mat_solver_type': 'mumps'}
#solve(a == L, y, bcs=bcs, solver_parameters=params)
solve(a == L, y, solver_parameters=params)

#Computing isometry defect
defect = dot(grad(y).T, grad(y)) - Identity(2)
Norm = sqrt(inner(defect, defect))
DG = FunctionSpace(mesh, 'DG', 0)
Defect = Function(DG)
Defect.interpolate(Norm)
D = Defect.dat.data_ro.max()
PETSc.Sys.Print('Iso defect: %.3e' % D)

#Computing total energy
en = .5 * inner(grad(grad(y)), grad(grad(y))) * dx - inner(f, y) * dx
en += .5 * pen_1 / avg(h) * inner(jump(grad(y)), jump(grad(y))) * dS + .5 * pen_0 / avg(h)**3 * inner(jump(y), jump(y)) * dS
en -= inner(dot(avg(grad(grad(y))), n('+')), jump(grad(y))) * dS
E = assemble(en)
PETSc.Sys.Print('Total energy: %.3e' % E)

sys.exit()

#Writing solution
file = VTKFile('sol_no_iso.pvd')
file.write(y)

#Save results
with CheckpointFile("sol_no_iso.h5", 'w') as afile:
    afile.save_mesh(mesh)
    afile.save_function(y)
