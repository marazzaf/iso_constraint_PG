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
mu_proj = Function(W) #Stores projected direction
G_prev = Function(W) #Stores previous gradient
G_prev.interpolate(grad(y0))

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

##Dirichlet boundary conditions
#alpha = 1e-2 #1e-3 #5e-5
#yD = as_vector((x[0]-sign(x[0])*alpha*1.4, x[1], 0))
##bcs = [DirichletBC(Z.sub(0), g, 1), DirichletBC(Z.sub(0), g, 3)]

#Imposing weakly the Dirichlet BC
#F_bc = -pen_0 / h**3 * inner(yD, w) * ds(1)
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
tau = Constant(hmax) #time step
#tau = 1e-2
#tau = 1e-4
F += inner(mu, grad(w)) / tau * dx

#Adding the terms for the Lagrange multiplier
F += inner(gamma, dot(grad(w).T, grad(y)) + dot(grad(y).T, grad(w))) * dx #test
#F += inner(gamma, dot(grad(w).T, G_prev) + dot(G_prev.T, grad(w))) * dx #ref
F += inner(zeta, dot(mu.T, G_prev) + dot(G_prev.T, mu)) * dx

#Last line of the equation with the exponential of the Stiefel manifold
A = dot(G_prev.T, mu)
Exp = expm3((dot(mu, G_prev.T) - dot(G_prev, mu.T)))
Exp = dot(Exp, G_prev)
F += inner(grad(y) - dot(Exp, expm2(-A)), v) * dx(metadata={"quadrature_degree": 10}) #0

#Solver parameters
parameters={
    "snes_type": "newtonls",
    "ksp_type": "preonly",
    "pc_type": "lu",
    'pc_factor_mat_solver_type': 'mumps'}

#Computing isometry defect
defect = dot(grad(sol.sub(0)).T, grad(sol.sub(0))) - Identity(2)
Norm = sqrt(inner(defect, defect))
DG = FunctionSpace(mesh, 'DG', 0)
Defect = Function(DG)
Defect.interpolate(Norm)
D = Defect.dat.data_ro.max()

#Wrong isometry defect
#D = assemble(Norm * dx(metadata={"quadrature_degree": 0}))
#Initial isometry defect
PETSc.Sys.Print('Initial D_h(y_h): %.3e' % D)

#Store result as hdf5 file
with CheckpointFile("sol.h5", 'w') as afile:
    afile.save_mesh(mesh)
func = Function(V, name='sol')

#Computing total energy
en = .5 * inner(grad(grad(sol.sub(0))), grad(grad(sol.sub(0)))) * dx - inner(f, sol.sub(0)) * dx
en += .5 * pen_1 / avg(h) * inner(jump(grad(sol.sub(0))), jump(grad(sol.sub(0)))) * dS + .5 * pen_0 / avg(h)**3 * inner(jump(sol.sub(0)), jump(sol.sub(0))) * dS
en -= inner(dot(avg(grad(grad(sol.sub(0)))), n('+')), jump(grad(sol.sub(0)))) * dS
E = assemble(en)
PETSc.Sys.Print('Total energy: %.3e' % E)

#Projection onto the Tangent Space to the Stiefel manifold
def projection(U, W):
    aux = dot(U.T, W)
    return W - dot(U, sym(aux))

#Iterative solve
eps = 1e-3
it = int(0)
delta_t = 1e-3 #1e-4
for alpha in np.arange(delta_t, 1+delta_t, step=delta_t):
    it += 1 #Iteration count
    PETSc.Sys.Print('alpha: %.3e' % alpha)
    PETSc.Sys.Print('Iteration: %i' % it)

    #Writing the current BC
    yD = as_vector((x[0]-sign(x[0])*alpha*1.4, x[1], 0))
    F_bc = -pen_0 / h**3 * inner(yD, w) * ds(1)
    F_current = F + F_bc #nonlinear form with current BC

    #For subiterations
    error = 1e3
    E_prev = E
    i = 0 #count
    while error > eps:
        i += 1 #One more subiteration
        PETSc.Sys.Print('  subiteration: %i' % i)
    
        #Solving
        solve(F_current == 0, sol, solver_parameters=parameters)

        #Extra post-processing
        mu_proj.interpolate(projection(G_prev, sol.sub(1)))
        A_aux = dot(G_prev.T, mu_proj)
        Exp_aux = expm3((dot(mu_proj, G_prev.T) - dot(G_prev, mu_proj.T)))
        Exp_aux = dot(Exp_aux, G_prev)
        G_prev.interpolate(dot(Exp_aux, expm2(-A_aux)))

        #Updating previous solution
        y_prev.assign(sol.sub(0))

        ##Computing error (H^2_h norm)
        #delta = sol.sub(0) - y_prev
        #err1 = norm(grad(grad(delta)), 'l2')**2
        #err2 = assemble(inner(jump(grad(delta)), jump(grad(delta))) / avg(h) * dS)
        #err3 = assemble(inner(jump(delta), jump(delta)) / avg(h)**3 * dS)
        #error = sqrt(err1 + err2 + err3)
        #PETSc.Sys.Print('    Error: %.3e' % error)

        #Print energy and iso defect
        Defect.interpolate(Norm)
        D = Defect.dat.data_ro.max()
        PETSc.Sys.Print('    D_h(y_h): %.3e' % D)

        #Comuting energy error
        E = assemble(en)
        error = abs(E - E_prev) / float(tau)
        E_prev = E
        PETSc.Sys.Print('    Total energy: %.3e' % E)
        PETSc.Sys.Print('    Error energy: %.3e' % error)

    #Write result
    func.assign(sol.sub(0))
    with CheckpointFile("sol.h5", 'a') as afile:
        afile.save_function(func, idx=it)
    #sys.exit()
