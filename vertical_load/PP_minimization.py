from firedrake import *
from firedrake.petsc import PETSc
from firedrake.output import VTKFile
import sys
from scipy.special import factorial
sys.path.append('../')
#from expm import expm3
from expm3_fix import expm3

#For performance
parameters["form_compiler"]["quadrature_degree"] = 10

##Loading mesh and initial guess for the deformation
#with CheckpointFile("deformation.h5", 'r') as afile:
#    mesh = afile.load_mesh("mesh")
#    y0 = afile.load_function(mesh, "deformation")

#Square domain
N = 25
H = 4
mesh = RectangleMesh(N, N, H, H, diagonal='crossed', name='mesh')

#Mesh size
h_func = Function(FunctionSpace(mesh, "DG", 0)).interpolate(CellDiameter(mesh))
hmax = h_func.dat.data.max()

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
pen_1 = 11e2
pen_0 = 5e3
F += pen_1 / avg(h) * inner(jump(grad(y)), jump(grad(w))) * dS
F += pen_0 / avg(h)**3 * inner(jump(y), jump(w)) * dS #for DG

#Symmetry and penalty terms for nonconformity
n = FacetNormal(mesh)
F -= inner(avg(dot(grad(grad(y)), n)), jump(grad(w))) * dS
F -= inner(avg(dot(grad(grad(w)), n)), jump(grad(y))) * dS #symmetry term
F += inner(avg(dot(grad(div(grad(y))), n)), jump(w)) * dS #Term for higher-order
F += inner(avg(dot(grad(div(grad(w))), n)), jump(y)) * dS #symmetry term

#Volume load
f = Constant((0, 0, 2.5e-2))
#f = Constant((0, 0, 0)) #test
F += -inner(f, w) * dx

#Dirichlet boundary conditions
yD = as_vector((x[0], x[1], 0))
#bcs = [DirichletBC(Z.sub(0), g, 1), DirichletBC(Z.sub(0), g, 3)]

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

#Adding the term for the tangent direction
tau = hmax #time step
#tau = 1e-5
F += inner(mu, grad(w)) / tau * dx

#Adding the terms for the Lagrange multiplier
F += inner(gamma, dot(grad(w).T, grad(y_prev)) + dot(grad(y_prev).T, grad(w))) * dx
F += inner(zeta, dot(mu.T, grad(y_prev)) + dot(grad(y_prev).T, mu)) * dx

#Last line of the equation with the exponential of the Stiefel manifold
#A = dot(grad(y_prev).T, lmbda)
#Exp = expm3(-dot(dot(grad(y_prev), A), grad(y_prev).T) + dot(lmbda, grad(y_prev).T) - dot(grad(y_prev), lmbda.T))
Exp = expm3((dot(mu, grad(y_prev).T) - dot(grad(y_prev), mu.T)))
F += inner(grad(y) - dot(Exp, grad(y_prev)), v) * dx


#Nonlinear problem
problem = NonlinearVariationalProblem(F, sol) #, bcs=bcs)

#Solver parameters
solver = NonlinearVariationalSolver(problem, solver_parameters={
    #"snes_monitor": None,
    "snes_type": "newtonls",
    "ksp_type": "preonly",
    "pc_type": "lu",
    'pc_factor_mat_solver_type': 'mumps',
    #'ksp_monitor': None
})

#Computing isometry defect
defect = dot(grad(sol.sub(0)).T, grad(sol.sub(0))) - Identity(2)
Norm = sqrt(inner(defect, defect))
D = assemble(Norm * dx)
#Initial isometry defect
PETSc.Sys.Print('Initial D_h(y_h): %.3e' % D)

#Store result as hdf5 file
with CheckpointFile("sol.h5", 'a') as afile:
    afile.save_mesh(mesh)
func = Function(V, name='sol')

#Computing total energy
en = .5 * inner(grad(grad(sol.sub(0))), grad(grad(sol.sub(0)))) * dx - inner(f, sol.sub(0)) * dx
en += .5 * pen_1 / avg(h) * inner(jump(grad(sol.sub(0))), jump(grad(sol.sub(0)))) * dS + .5 * pen_0 / avg(h)**3 * inner(jump(sol.sub(0)), jump(sol.sub(0))) * dS
en -= inner(dot(avg(grad(grad(sol.sub(0)))), n('+')), jump(grad(sol.sub(0)))) * dS
E = assemble(en)
PETSc.Sys.Print('Total energy: %.3e' % E)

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
    #try:
    #    solver.solve()
    #except ConvergenceError:
    #
    #    #Writing test
    #    file = VTKFile('test.pvd')
    #    func = Function(W)
    #    func.interpolate(expm3(sol.sub(1)))
    #    file.write(func)
    #    sys.exit()
    #    
    #    print(np.isnan(sol.sub(0).dat.data))
    #    sys.exit()
    #    PETSc.Sys.Print('Error')
    #    #Writing solution
    #    file = VTKFile('sol_LVPP.pvd')
    #    file.write(sol.sub(0),sol.sub(1))
    #    sys.exit()
    #    #break
    #    #pass 

    #Computing error (H^2_h norm)
    delta = sol.sub(0) - y_prev
    #error = norm(delta, 'l2')
    err1 = norm(grad(grad(delta)), 'l2')**2
    err2 = assemble(inner(jump(grad(delta)), jump(grad(delta))) / avg(h) * dS)
    err3 = assemble(inner(jump(delta), jump(delta)) / avg(h)**3 * dS)
    error = sqrt(err1 + err2 + err3)
    PETSc.Sys.Print('  Error: %.3e' % error)
    #Updating previous solution
    y_prev.assign(sol.sub(0))

    #Print energy and iso defect
    D = assemble(Norm * dx)
    PETSc.Sys.Print('  D_h(y_h): %.3e' % D)
    E = assemble(en)
    PETSc.Sys.Print('  Total energy: %.3e' % E)

    #Write result
    func.assign(sol.sub(0))
    with CheckpointFile("sol.h5", 'a') as afile:
        afile.save_function(func)
