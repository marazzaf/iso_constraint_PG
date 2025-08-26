from firedrake import *
from firedrake.petsc import PETSc
from firedrake.output import VTKFile
import sys
from scipy.special import factorial
from expm import expm
import numpy as np

#For performance
parameters["form_compiler"]["quadrature_degree"] = 40

##Loading mesh and initial guess for the deformation
#with CheckpointFile("sol_no_iso.h5", 'r') as afile:
#    meshR = afile.load_mesh("mesh")
#    y_no_iso = afile.load_function(meshR, "deformation")

#Square domain
N = 50
H = 4
mesh = RectangleMesh(N, N, H, H, diagonal='crossed', name='mesh')

#Mesh size
h_func = Function(FunctionSpace(mesh, "DG", 0)).interpolate(CellDiameter(mesh))
hmax = h_func.dat.data.max()
tau = hmax #time step

#FEM spaces
V = VectorFunctionSpace(mesh, 'DG', 2, dim=3)
W = TensorFunctionSpace(mesh, 'DG', 0, shape=(3,2))
Z = V * W
PETSc.Sys.Print('Nb dof: %i' % Z.dim())

#Initial guess
x = SpatialCoordinate(mesh)
y0 = as_vector((x[0], x[1], 0)) #Initial guess in the Stiefel manifold

#Solution
sol = Function(Z, name='sol')
sol.sub(0).interpolate(y0) #Put initial guess in the function
y_prev = Function(V) #previous solution
y_prev.interpolate(y0)

#Projection onto the Stiefel manifold
def projection(U, W):
    aux = dot(U.T, W)
    return W - dot(U, sym(aux))

##Compute initial guess for lambda
#y_no_iso2 = Function(V)
#y_no_iso2.sub(0).interpolate(y_no_iso[0])
#y_no_iso2.sub(1).interpolate(y_no_iso[1])
#y_no_iso2.sub(2).interpolate(y_no_iso[2])
##sol.sub(0).assign(y_no_iso2)
##sol.sub(1).interpolate(tau * projection(grad(y_prev), grad(y_prev) - grad(y_no_iso2)))

#Bilinear form
y,lmbda = split(sol)
w,v = TestFunctions(Z)
F = inner(grad(grad(y)), grad(grad(w))) * dx

#Penalty term for jumps
h = CellDiameter(mesh)
pen_1 = 11e2
pen_0 = 5e3
F += pen_1 / avg(h) * inner(jump(grad(y)), jump(grad(w))) * dS
F += pen_0 / avg(h)**3 * inner(jump(y), jump(w)) * dS #for DG

#Symmetry and penalty terms for nonconformity
n = FacetNormal(mesh)
F += -inner(avg(dot(grad(grad(y)), n)), jump(grad(w))) * dS
F += -inner(avg(dot(grad(grad(w)), n)), jump(grad(y))) * dS #symmetry term
F += -inner(avg(dot(grad(div(grad(y))), n)), jump(w)) * dS #Term for higher-order
F += -inner(avg(dot(grad(div(grad(w))), n)), jump(y)) * dS #symmetry term

#Volume load
#f = Constant((0, 0, 2.5e-2)) #ref
f = Constant((0, 0, 0)) #test
F += -inner(f, w) * dx

#Dirichlet boundary conditions
g = as_vector((x[0], x[1], 0))
#bcs = [DirichletBC(Z.sub(0), g, 1), DirichletBC(Z.sub(0), g, 3)]

#Imposing weakly the Dirichlet BC
F -= pen_0 / h**3 * inner(g, w) * (ds(1) + ds(3))
F += pen_0 / h**3 * inner(y, w) * (ds(1) + ds(3))

#Imposing weakly the normal gradient
Phi = Constant(((1, 0), (0, 1), (0, 0)))
F += -pen_1 / h * inner(dot(grad(w), n), dot(Phi,n)) * (ds(1) + ds(3))
F += pen_1 / h * inner(dot(grad(y), n), dot(grad(w),n)) * (ds(1) + ds(3))

#Adding a symmetric Nitsche penalty since space does not verify the BC
F += -inner(dot(grad(grad(y)), n), grad(w)) * (ds(1) + ds(3))
F += -inner(dot(grad(grad(w)), n), grad(y)) * (ds(1) + ds(3)) #symmetry term
F += inner(dot(grad(grad(w)), n), Phi) * (ds(1) + ds(3))

#Coding the rhs for the LVPP
#tau = 10 * hmax #test
F += inner(lmbda, grad(w)) / tau * dx
#F += inner(lmbda, grad(w)) * dx

#Extra terms
##F += inner(y - y_prev, w) / tau * dx #For H^2 norm
#F += inner(jump(y-y_prev), jump(w)) / avg(h)**3 / tau * dS #For H^2_h norm
##F += inner(jump(grad(y-y_prev)), jump(grad(w))) / avg(h) / tau * dS #For H^2_h norm
#F += inner(grad(grad(y-y_prev)), grad(grad(w))) / tau * dx #For H^2 norm

#Stabilization for lmbda
eps = .1
#F += eps * h**3 * inner(lmbda, v) * dx + eps * h**3 * inner(grad(lmbda), grad(v)) * dx

#Coding the second line of the system
F += inner(grad(y), v) * dx

#Exp of the projection
proj = projection(grad(y_prev), lmbda) #tau * projection(grad(y_prev), lmbda)
#proj = lmbda #test
A = dot(grad(y_prev).T, proj)
alpha = 0 #-.5 #Euclidean # 0 #canonical
Exp = expm(-(2*alpha+1)/(alpha+1) * dot(dot(grad(y_prev), A), grad(y_prev).T) + dot(proj, grad(y_prev).T) - dot(grad(y_prev), proj.T))
Exp = dot(Exp, grad(y_prev)) #for both
#Exp = dot(Exp, expm(alpha/(alpha+1) * A)) #activate for Euclidean
F += -inner(Exp, v) * dx

#Nonlinear problem
problem = NonlinearVariationalProblem(F, sol) #, bcs=bcs)

##Nullspace
#v_basis = VectorSpaceBasis(constant=True)
#nullspace = MixedVectorSpaceBasis(Z, [Z.sub(0), v_basis])

#Solver parameters
#'ksp_type': 'preonly', "pc_type": "lu", 'pc_factor_mat_solver_type': 'mumps',
#nullspace=nullspace
solver = NonlinearVariationalSolver(problem, solver_parameters={
    'ksp_rtol': 1e-8,
    "snes_monitor": None,
    "snes_type": "newtonls",
    #"snes_linesearch_type": "l2",
    #'snes_view': None,
    'snes_rtol': 1e-5,
    #'snes_atol': 1e-5,
    #'snes_max_it': 10,
    #"ksp_type": "preonly",
    #"pc_type": "lu",
    #'pc_factor_mat_solver_type': 'mumps',
    'ksp_monitor': None,
    'snes_monitor_true_residual': None})
    #'snes_converged_reason': None,
    #"mat_mumps_icntl_11": 1})  # Enables reciprocal condition number estimation

##Test
#file = VTKFile('test.pvd')
#XX = TensorFunctionSpace(mesh, 'DG', 0, shape=(3,3))
#func = Function(XX, name='test')
##func.interpolate(dot(sol.sub(1), grad(y_prev).T) - dot(grad(y_prev), sol.sub(1).T))
#func.interpolate(expm(dot(sol.sub(1), grad(y_prev).T) - dot(grad(y_prev), sol.sub(1).T)))
#file.write(func)
#sys.exit()


#Iterative solve
error = 1e3
eps = 1e-5
i = 0
i_max = 50
#tau = 1
while error > eps and i < i_max:
    #One more iteration
    i += 1
    PETSc.Sys.Print('Iteration: %i' % i)
    
    #Solving
    #solver.solve()
    try:
        solver.solve()
    except ConvergenceError:

        #Writing test
        file = VTKFile('test.pvd')
        XX = TensorFunctionSpace(mesh, 'DG', 0, shape=(3,3))
        func = Function(XX, name='test')
        A = dot(grad(y_prev).T, sol.sub(1))
        #func.interpolate(expm(-dot(dot(grad(y_prev), A), grad(y_prev).T) + dot(sol.sub(1), grad(y_prev).T) - dot(grad(y_prev), sol.sub(1).T)))
        #func.interpolate(expm(dot(sol.sub(1), grad(y_prev).T)))
        #func.interpolate(expm(dot(sol.sub(1), grad(y_prev).T) - dot(grad(y_prev), sol.sub(1).T)))
        #func.interpolate(expm(dot(sol.sub(1), grad(y_prev).T) - dot(sol.sub(1), grad(y_prev).T)))
        func.interpolate(dot(sol.sub(1), grad(y_prev).T) - dot(grad(y_prev), sol.sub(1).T))
        func.interpolate(expm(dot(sol.sub(1), grad(y_prev).T) - dot(grad(y_prev), sol.sub(1).T)))
        file.write(func)
        #sys.exit()

        #Saving lambda
        with CheckpointFile("lambda.h5", 'w') as afile:
            afile.save_mesh(mesh)
            lmbda = Function(W, name='lambda')
            lmbda.assign(sol.sub(1))
            afile.save_function(lmbda)
        
        #print(np.where(np.isnan(sol.sub(0).dat.data)))
        #sys.exit()
        PETSc.Sys.Print('Error')
        #Writing solution
        file = VTKFile('sol_LVPP.pvd')
        file.write(sol.sub(0),sol.sub(1))
        sys.exit()
        #break
        #pass 

    #Computing error (H^2_h norm?)
    error = norm(sol.sub(0) - y_prev, 'l2')
    PETSc.Sys.Print('  Error: %.3e' % error)
    y_prev.assign(sol.sub(0))

    #Getting results
    y,lmbda = sol.sub(0),sol.sub(1)

    #Computing isometry defect
    defect = dot(grad(y).T, grad(y)) - Identity(2)
    D = norm(defect, 'l1')
    PETSc.Sys.Print('  Iso defect: %.3e' % D)

    #Computing total energy
    en = .5 * inner(grad(grad(y)), grad(grad(y))) * dx - inner(f, y) * dx
    E = assemble(en)
    PETSc.Sys.Print('  Total energy: %.3e\n' % E)

    #Writing solution
    file = VTKFile('sol_LVPP.pvd')
    file.write(y,lmbda)

    with CheckpointFile("sol_LVPP.h5", 'w') as afile:
        afile.save_mesh(mesh)
        afile.save_function(sol)

    ##Update step size
    #tau *= 2

