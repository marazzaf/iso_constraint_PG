from firedrake import *
from firedrake.petsc import PETSc
from firedrake.output import VTKFile
import sys

#Square domain
N = 60 #10 #20 #40 #60
H = 4
mesh = RectangleMesh(N, N, H, H, diagonal='crossed', name='mesh')

#Mesh size
h_func = Function(FunctionSpace(mesh, "DG", 0)).interpolate(CellDiameter(mesh))
hmax = h_func.dat.data.max()
PETSc.Sys.Print('Mesh size: %.3e' % hmax)

#FEM space
V = VectorFunctionSpace(mesh, 'DG', 2, dim=3)
W = TensorFunctionSpace(mesh, 'DG', 0, symmetry=True)
Z = V * W
PETSc.Sys.Print('Nb dof: %i' % Z.dim())
PETSc.Sys.Print('Nb cells: %i' % (W.dim()//3))
sys.exit()

#Dirichlet boundary conditions
x = SpatialCoordinate(mesh)
g = as_vector((x[0], x[1], 0))

#Solution
sol = Function(Z, name='sol')
sol.sub(0).interpolate(g) #Storing initial guess
phi,Lag = split(sol)

#Bilinear form
y,lmbda = TrialFunctions(Z)
w,mu = TestFunctions(Z)
a = inner(grad(grad(y)), grad(grad(w))) * dx

#Gradient flow for isometry constraint
tau = Constant(hmax) #time step
#tau = Constant(.5) #test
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
a += inner(lmbda, dot(grad(phi).T, grad(w)) + dot(grad(w).T, grad(phi))) * dx(metadata={"quadrature_degree": 0})
a += inner(mu, dot(grad(phi).T, grad(y)) + dot(grad(y).T, grad(phi))) * dx(metadata={"quadrature_degree": 0})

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
f = Constant((0, 0, 1)) #Constant((0, 0, 2.5e-2))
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

#Computing total energy
en = .5 * inner(grad(grad(sol.sub(0))), grad(grad(sol.sub(0)))) * dx - inner(f, sol.sub(0)) * dx
en += .5 * pen_1 / avg(h) * inner(jump(grad(sol.sub(0))), jump(grad(sol.sub(0)))) * dS + .5 * pen_0 / avg(h)**3 * inner(jump(sol.sub(0)), jump(sol.sub(0))) * dS
en -= inner(dot(avg(grad(grad(sol.sub(0)))), n('+')), jump(grad(sol.sub(0)))) * dS
E = assemble(en)
PETSc.Sys.Print('Total energy: %.3e' % E)

#Computing isometry defect
defect = dot(grad(sol.sub(0)).T, grad(sol.sub(0))) - Identity(2)
Norm = sqrt(inner(defect, defect))
DG = FunctionSpace(mesh, 'DG', 0)
Defect = Function(DG)
Defect.interpolate(Norm)
D = Defect.dat.data_ro.max()
#Initial isometry defect
PETSc.Sys.Print('Initial D_h(y_h): %.3e' % D)

#Loop for the gradient flow
tol = 1e-4 #tol on energy variation
error = 1
E_prev = E
i = 1
while error > tol:
    PETSc.Sys.Print('Iteration %i' % i)
    solve(a == L, delta_sol, solver_parameters = parameters)
    i += 1

    #Update
    error = norm(delta_sol.sub(0), 'l2')
    PETSc.Sys.Print('  Error: %.3e' % error)
    sol.sub(0).assign(sol.sub(0) + delta_sol.sub(0))

    #Print iso defect
    Defect.interpolate(Norm)
    D = Defect.dat.data_ro.max()
    PETSc.Sys.Print('  D_h(y_h): %.3e' % D)

    #computing energy error
    E = assemble(en)
    error = abs(E - E_prev) / float(tau)
    E_prev = E
    PETSc.Sys.Print('  Error energy: %.3e' % error)
    PETSc.Sys.Print('  Total energy: %.3e' % E)

    ##Writing solution
    #file = VTKFile('sol_gf.pvd')
    #file.write(y)
    #
    #with CheckpointFile("sol_gf.h5", 'w') as afile:
    #    afile.save_mesh(mesh)
    #    afile.save_function(sol)
