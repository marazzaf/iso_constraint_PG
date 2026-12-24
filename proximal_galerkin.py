"""Proximal Galerkin method for the isometry constraint (Algorithm 1).

Notation as in the paper: the deformation y is a discontinuous P2 function, the tangent direction mu a P0 function with values in the
3x2 matrices, and the Lagrange multiplier gamma a P0 function with values in the symmetric 2x2 matrices. The isometry constraint is
imposed at the barycenter x_T of each cell T.
"""
import csv
import math
import os
from firedrake import *
from firedrake.petsc import PETSc

dx0 = dx(metadata={"quadrature_degree": 0}) #one-point quadrature at the barycenters

#Direct solver
MUMPS = {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps", "mat_mumps_icntl_14": 100}


def Exp(G, W):
    """Exponential map of St(3,2) at G in the tangent direction W: exp(W G^T - G W^T) G exp(-G^T W).

    The arguments of both matrix exponentials are skew-symmetric, so the exponentials are rotations. The first one is computed with
    Rodrigues' formula.
    """
    K = dot(W, G.T) - dot(G, W.T)
    r = sqrt(K[2, 1]**2 + K[0, 2]**2 + K[1, 0]**2 + 1e-14) #angle; the shift avoids 0/0
    R = Identity(3) + sin(r) / r * K + 2 * (sin(r / 2) / r)**2 * dot(K, K)
    a = dot(G.T, W)[0, 1]
    return dot(dot(R, G), as_matrix(((cos(a), -sin(a)), (sin(a), cos(a)))))


def l_h(G, dG, gamma):
    """Integrand of the trilinear form l_h; it has to be integrated with dx0"""
    return inner(gamma, dot(G.T, dG) + dot(dG.T, G))


class Plate:
    """Discrete energy E_h of a plate with the volume load f, clamped on the boundary parts with the markers in clamped.

    yD, GD: deformation and its normal derivative on the clamped sides
    """

    def __init__(self, mesh, clamped, yD, GD, f, pen_0=1e2, pen_1=1e2):
        self.V = VectorFunctionSpace(mesh, 'DG', 2, dim=3)
        self.dsD, self.yD, self.GD, self.f = ds(clamped), yD, GD, f
        self.pen_0, self.pen_1 = Constant(pen_0), Constant(pen_1)

    def energy(self, y):
        """E_h(y). The jumps on the clamped sides contain the boundary data, which only changes E_h by a constant."""
        mesh = self.V.mesh()
        n = FacetNormal(mesh)
        h = FacetArea(mesh) #length h_e of the edge
        H = grad(grad(y))
        E = .5 * inner(H, H) * dx - inner(self.f, y) * dx

        #Interior edges
        E -= inner(dot(avg(H), n('+')), jump(grad(y))) * dS
        E += .5 * self.pen_1 / avg(h) * inner(jump(grad(y)), jump(grad(y))) * dS
        E += .5 * self.pen_0 / avg(h)**3 * inner(jump(y), jump(y)) * dS

        #Clamped sides
        jump_y, jump_G = y - self.yD, dot(grad(y), n) - self.GD
        E -= inner(dot(dot(H, n), n), jump_G) * self.dsD
        E += .5 * self.pen_1 / h * inner(jump_G, jump_G) * self.dsD
        E += .5 * self.pen_0 / h**3 * inner(jump_y, jump_y) * self.dsD
        return E

    def a_h(self, v, w):
        """Bilinear form a_h(v, w), the second derivative of E_h"""
        y = Function(self.V)
        return derivative(derivative(self.energy(y), y, w), y, v)

    def H2h(self, v, w):
        """Inner product of the discrete H^2 norm"""
        mesh = self.V.mesh()
        n = FacetNormal(mesh)
        h = FacetArea(mesh)
        a = inner(grad(grad(v)), grad(grad(w))) * dx
        a += inner(jump(grad(v)), jump(grad(w))) / avg(h) * dS + inner(jump(v), jump(w)) / avg(h)**3 * dS
        a += inner(dot(grad(v), n), dot(grad(w), n)) / h * self.dsD + inner(v, w) / h**3 * self.dsD
        return a


def save_log(log, filename, append=False):
    """Writes a list of dictionaries, one per line, to a csv file"""
    if COMM_WORLD.rank == 0:
        append = append and os.path.exists(filename)
        with open(filename, 'a' if append else 'w', newline='') as file:
            writer = csv.DictWriter(file, log[0].keys(), lineterminator='\n')
            if not append:
                writer.writeheader()
            writer.writerows(log)


def maximum(expr, Q):
    """Maximum over all cells of an expression that is constant on each cell"""
    with Function(Q).interpolate(expr).dat.vec_ro as v:
        return v.max()[1]


class ProximalGalerkin:
    """Algorithm 1.

    plate:      discrete energy
    y:          initial guess in A_h; each iteration overwrites it
    tau_max:    maximal step size
    sigma:      parameter in the stopping condition for Newton's method, a_h(z, z) / 2 <= sigma tau / 2 ||mu||^2 (see below for z)
    radius:     bound on the lengths tau |mu| of the geodesics (Assumption 1)
    max_newton: maximal number of Newton steps per step size
    """

    def __init__(self, plate, y, tau_max, sigma=.5, radius=math.pi/2, max_newton=8):
        self.plate, self.y, self.tau_max = plate, y, tau_max
        self.sigma, self.radius, self.max_newton = sigma, radius, max_newton
        mesh, V = plate.V.mesh(), plate.V
        W = TensorFunctionSpace(mesh, 'DG', 0, shape=(3,2)) #Tangent vector
        X = TensorFunctionSpace(mesh, 'DG', 0, symmetry=True) #Lagrange multiplier
        Z = V * W * X
        self.Q = FunctionSpace(mesh, 'DG', 0)
        self.nb_dof, self.nb_cells = Z.dim(), self.Q.dim()

        #Gradient of the current iterate at the barycenters
        self.G = Function(W).interpolate(grad(y))

        #Nonlinear problem of one iteration. The multiplier term is evaluated at the midpoint of the old and the new gradient, which is
        #written as (G + Exp_G(tau mu)) / 2, so the problem is linear in y. Then the Newton iterates of mu and gamma do not depend on the
        #corrections of y below, and it suffices to correct y before the stopping condition is checked.
        self.tau = Constant(tau_max)
        self.sol = Function(Z, name='solution')
        y_, mu, gamma = split(self.sol)
        w, v, zeta = TestFunctions(Z)
        G_new = Exp(self.G, self.tau * mu)
        F = derivative(plate.energy(y_), self.sol)
        F += inner(mu, grad(w)) * dx0 + l_h((self.G + G_new) / 2, grad(w), gamma) * dx0
        F += inner(grad(y_) - G_new, v) * dx0
        F += l_h(self.G, mu, zeta) * dx0
        problem = NonlinearVariationalProblem(F, self.sol)
        parameters = dict(MUMPS, snes_type='newtonls', snes_linesearch_type='basic', snes_max_it=max_newton)
        self.solver = NonlinearVariationalSolver(problem, solver_parameters=parameters)
        self.solver.snes.setConvergenceTest(self.test)

        #Retracted Newton's method: y_new = y + (Exp_G(tau mu) - grad(y)(x_T)) (x - x_T) on each cell T, so the gradient G_new of y_new at the
        #barycenters is always isometric, no matter when the method is stopped
        self.y_new, self.G_new = Function(V), Function(W)
        x = SpatialCoordinate(mesh)
        x_T = Function(VectorFunctionSpace(mesh, 'DG', 0)).interpolate(x)
        y_, mu, gamma = self.sol.subfunctions
        G_ = Function(W)
        self.corrections = [(self.G_new, Exp(self.G, self.tau * mu)), (G_, grad(y_)), (self.y_new, y_ + dot(self.G_new - G_, x - x_T))]

        #Residual of the first equation: a_h(z, w) = DE_h(y_new)(w) + (mu, grad(w)) + l_h((G + G_new) / 2; grad(w), gamma) for all w.
        #The matrix of a_h does not change, so it is factorized only once.
        self.z = Function(V)
        w = TestFunction(V)
        r = derivative(plate.energy(self.y_new), self.y_new, w)
        r += inner(mu, grad(w)) * dx0 + l_h((self.G + self.G_new) / 2, grad(w), gamma) * dx0
        problem = LinearVariationalProblem(plate.a_h(TrialFunction(V), w), r, self.z, constant_jacobian=True)
        self.residual_solver = LinearVariationalSolver(problem, solver_parameters=MUMPS)
        self.residual = .5 * plate.a_h(self.z, self.z)
        self.proximal_term = .5 * self.tau * inner(mu, mu) * dx

        #Energy and isometry defect
        self.energy = plate.energy(y)
        self.defect = dot(grad(y).T, grad(y)) - Identity(2)

    def test(self, snes, it, norms):
        """Corrects the Newton iterate and checks the stopping condition"""
        reason = PETSc.SNES.ConvergedReason
        if it == 0:
            return reason.ITERATING
        with self.sol.dat.vec_wo as v:
            snes.getSolution().copy(v)
        for function, expr in self.corrections:
            function.interpolate(expr)
        self.residual_solver.solve()
        if assemble(self.residual) <= self.sigma * assemble(self.proximal_term):
            return reason.CONVERGED_FNORM_ABS
        return reason.DIVERGED_MAX_IT if it >= self.max_newton else reason.ITERATING

    def step(self):
        """One iteration. Returns the step size, the number of rejected step sizes, the number of Newton steps for the accepted step
        size and for the rejected ones, and tau times the maximum norms of mu and gamma."""
        tau, rejected, wasted = self.tau_max, 0, 0
        mu, gamma = self.sol.subfunctions[1:]
        while True:
            self.tau.assign(tau)
            #Newton's method starts at (y^k, 0, 0)
            self.sol.assign(0)
            self.sol.subfunctions[0].assign(self.y)
            try:
                self.solver.solve()
                length = tau * maximum(sqrt(inner(mu, mu)), self.Q)
                if length <= self.radius:
                    break
            except ConvergenceError:
                pass
            wasted += self.solver.snes.getIterationNumber()
            rejected += 1
            if rejected > 30:
                raise ConvergenceError('No step size was accepted')
            tau /= 2
        self.y.assign(self.y_new)
        self.G.assign(self.G_new)
        newton = self.solver.snes.getIterationNumber()
        return tau, rejected, newton, wasted, length, tau * maximum(sqrt(inner(gamma, gamma)), self.Q)

    def solve(self, tol, max_it=10000, log=None):
        """Iterates until |E_h(y^k) - E_h(y^{k+1})| / tau < tol. Prints a line for each iteration, and appends it to the list log."""
        E = assemble(self.energy)
        for k in range(1, max_it + 1):
            E_prev = E
            tau, rejected, newton, wasted, length, length_gamma = self.step()
            E = assemble(self.energy)
            error = abs(E - E_prev) / tau
            row = {'iteration': k, 'tau': tau, 'rejected': rejected, 'newton': newton, 'newton_rejected': wasted, 'energy': E,
                   'energy_error': error, 'defect': maximum(sqrt(inner(self.defect, self.defect)), self.Q), 'tau_mu_max': length,
                   'tau_gamma_max': length_gamma, 'mu_L2': norm(self.sol.subfunctions[1])}
            PETSc.Sys.Print('Iteration %i: tau %.3g (%i rejected), %i Newton steps, E_h %.6e, |dE_h|/tau %.2e, D_h %.1e, '
                            'tau|mu| %.3f, tau|gamma| %.3f, ||mu|| %.2e' % (k, tau, rejected, newton, E, error, row['defect'], length,
                                                                          length_gamma, row['mu_L2']))
            if log is not None:
                log.append(row)
            if error < tol:
                break
        return k
