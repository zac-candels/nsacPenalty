"""2D droplet on a wall: Allen-Cahn phase field + penalty Navier-Stokes
formulation with DUNE-FEM. Velocity is solved with PETSc (works in parallel);
phi and mu are advanced explicitly with a lumped mass matrix. Pressure is
approximated diagnostically by p = -penaltyParameter * div(u); no pressure
Poisson equation or velocity-projection step is used.

Run:  python nsfem_clean.py   or   mpirun -np N python nsfem_clean.py
"""
import argparse
import os
os.environ["DUNE_LOG_LEVEL"] = "ERROR"

import numpy as np
import ufl
import dune
import dune.fem
import dune.grid
import dune.alugrid
from dune.ufl import DirichletBC
from dune.common import comm
from petsc4py import PETSc


#%% Parameters

def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument("--penaltyParameter", type=float, default=1.0)
    parser.add_argument("--thetaDeg", type=int, default=30.0)

    return parser.parse_args()


args = parse_arguments() 

penaltyParameter = args.penaltyParameter
theta_deg = float(args.thetaDeg)
R0 = 2
A = 1.5
kappa = 0.02
interfaceThickness = np.sqrt(kappa/A)
M_tilde = 1
theta = theta_deg * np.pi / 180
nu = 0.1

# Penalty coefficient in p = -penaltyParameter * div(u).
# Larger values enforce incompressibility more strongly but worsen conditioning.
# This is a starting value, not a universal optimum: perform a sensitivity study.

Tfinal = 1500
L_x = 16
L_y = 4
xc, yc = L_x/2, R0 - 0.6*R0

useAMR = True
if useAMR:
    Nx, Ny, maxLevel = 40, 10, 5   # coarse base mesh, refined at the interface
else:
    Nx, Ny, maxLevel = 120, 40, 0

# Re-adapt the mesh to the moving interface every adaptEvery steps
# (0 = static mesh, refined only around the initial interface).
# Adapting PETSc-storage functions is lightly tested: after the first
# adaptation, max|u| in the log should not jump.
adaptEvery = 1000
outEvery = 1001




def phi_init(xx):
    """Initial tanh profile of the droplet, for spatial coordinate xx."""
    return -ufl.tanh((ufl.sqrt(pow(xx[0] - xc, 2) + pow(xx[1] - yc, 2)) - R0)
                     / (ufl.sqrt(2)*interfaceThickness))


def adapt_to_interface(phi, functions):
    marker = dune.fem.GridMarker(
        1 - phi**2,
        refineTolerance=0.2,
        coarsenTolerance=0.1,
        minLevel=0,
        maxLevel=maxLevel)
    dune.fem.gridAdapt(marker, functions)


#%% Mesh

domain = dune.grid.cartesianDomain([0.0, 0.0], [L_x, L_y], [Nx, Ny])
mesh = dune.fem.view.adaptiveLeafGridView(
    dune.alugrid.aluConformGrid(domain, lbMethod=9))
mesh.hierarchicalGrid.loadBalance()

# longest edge of the coarse mesh (before refinement)
h_min = np.inf
for element in mesh.elements:
    corners = np.asarray(element.geometry.corners)
    h_element = max(np.linalg.norm(a - b)
                    for i, a in enumerate(corners)
                    for b in corners[i + 1:])
    h_min = min(h_min, h_element)
h_min = comm.min(float(h_min))

# Pre-refine around the initial interface using a throwaway function on
# default storage, before any PETSc-storage space exists.
if maxLevel > 0:
    tmpSpace = dune.fem.space.lagrange(mesh, order=1)
    xt = ufl.SpatialCoordinate(tmpSpace)
    phi_t = tmpSpace.interpolate(phi_init(xt), name="phi_t")
    for _ in range(maxLevel):
        adapt_to_interface(phi_t, [phi_t])
        phi_t.interpolate(phi_init(xt))

# time step tied to the finest mesh size (the explicit phi/mu stage needs it)
if useAMR:
    h_min = h_min / 2**3
    dt = 0.001 * h_min * 1/penaltyParameter
else:
    dt = 0.001 * 1/penaltyParameter
beta_mass_diff = 0.01*dt
numSteps = int(Tfinal/dt)


outDirName = os.path.join(os.getcwd(), f"dt{dt:.1g}_penaltyParam{penaltyParameter}")
os.makedirs(outDirName, exist_ok=True)


#%% Function spaces
# velocity and pressure on PETSc storage (parallel linear solves);
# phi, mu on default storage so that .as_numpy keeps working

velFnSpace = dune.fem.space.lagrange(mesh, order=2, dimRange=2, storage="petsc")
phiFnSpace = dune.fem.space.lagrange(mesh, order=1)

velTrialFn = ufl.TrialFunction(velFnSpace)
velTestFn = ufl.TestFunction(velFnSpace)
phiTrialFn = ufl.TrialFunction(phiFnSpace)
phiTestFn = ufl.TestFunction(phiFnSpace)

V_vec3 = dune.fem.space.lagrange(mesh, order=1, dimRange=3)
vel3 = V_vec3.interpolate(dune.ufl.Constant((0, 0, 0)), name="vel")


#%% Discrete functions

x = ufl.SpatialCoordinate(phiFnSpace)

vel_n = velFnSpace.interpolate((0.0, 0.0), "vel_n")
vel_nP1 = vel_n.copy(name="vel_nP1")

phi_n = phiFnSpace.interpolate(phi_init(x), name="phi_n")
phi_nP1 = phi_n.copy(name="phi_nP1")
mu_n = phiFnSpace.interpolate(0, "mu_n")

zeroVelFn = velFnSpace.zero.copy()
zeroFn = phiFnSpace.zero.copy()

rhsFnTentVel = velFnSpace.zero.copy()
rhs_AC_fn = phiFnSpace.zero.copy()
rhs_Mu_fn = phiFnSpace.zero.copy()

# everything that has to survive (or be re-zeroed) if the mesh is re-adapted
all_fns = [vel_n, vel_nP1,
           phi_n, phi_nP1, mu_n,
           zeroVelFn, zeroFn,
           rhsFnTentVel,
           rhs_AC_fn, rhs_Mu_fn]

# mass-conservation correction: current deviation of the phase-field mass
mass_init = dune.fem.integrate((phi_n + 1) / 2)
mass_diff = dune.ufl.Constant(1e-9)


#%% Boundary conditions (no-slip on all four walls)

zeroVelocity = ufl.as_vector([0.0, 0.0])
bcVel = [
    DirichletBC(velFnSpace, zeroVelocity, x[0] <= 1e-8),         # left
    DirichletBC(velFnSpace, zeroVelocity, L_x - x[0] <= 1e-8),   # right
    DirichletBC(velFnSpace, zeroVelocity, x[1] <= 1e-8),         # bottom
    DirichletBC(velFnSpace, zeroVelocity, L_y - x[1] <= 1e-8),   # top
]
# No pressure boundary condition is required: pressure is eliminated as
# an independent unknown through the penalty relation.


#%% Bilinear and linear forms

tentVelBilinForm = ufl.dot(velTrialFn, velTestFn)*ufl.dx \
    + dt*nu*ufl.inner(ufl.grad(velTrialFn), ufl.grad(velTestFn))*ufl.dx \

tentVelLinForm = ufl.dot(vel_n, velTestFn)*ufl.dx \
    - dt*ufl.dot(
        ufl.dot(vel_n, ufl.nabla_grad(vel_n)),
        velTestFn
    )*ufl.dx \
    - dt*phi_n*ufl.dot(ufl.grad(mu_n), velTestFn)*ufl.dx \
    - dt*penaltyParameter*ufl.div(vel_n)*ufl.div(velTestFn)*ufl.dx

# Increment only: phi_n is added back after the lumped-mass division.
lin_form_AC = - dt*phiTestFn*ufl.dot(vel_n, ufl.grad(phi_n))*ufl.dx \
    - dt*M_tilde*phiTestFn*mu_n*ufl.dx \
    - (beta_mass_diff/dt)*mass_diff*ufl.sqrt(ufl.dot(ufl.grad(phi_n), ufl.grad(phi_n)))*phiTestFn*ufl.dx \
    - 0.5*dt**2*ufl.dot(vel_n, ufl.grad(phiTestFn))*ufl.dot(vel_n, ufl.grad(phi_n))*ufl.dx

lin_form_mu = A*phi_n*(phi_n**2 - 1)*phiTestFn*ufl.dx \
    + kappa*ufl.dot(ufl.grad(phi_n), ufl.grad(phiTestFn))*ufl.dx \
    + kappa/(np.sqrt(2)*interfaceThickness)*np.cos(theta)*(phi_n**2 - 1)*phiTestFn*ufl.ds(3)


#%% Operators (right-hand sides; the BCs make the constrained rows 0)

tentVelOp = dune.fem.operator.galerkin(
    [tentVelLinForm - ufl.dot(velTrialFn, velTestFn)*ufl.dx] + bcVel)
phi_form_op = dune.fem.operator.galerkin(
    lin_form_AC - phiTrialFn*phiTestFn*ufl.dx)
mu_form_op = dune.fem.operator.galerkin(
    lin_form_mu - phiTrialFn*phiTestFn*ufl.dx)

lumpOp = dune.fem.operator.galerkin(
    1.0*phiTestFn*ufl.dx - phiTrialFn*phiTestFn*ufl.dx)


#%% Linear solvers and lumped mass

def build_lumped_mass():
    lumpVec = phiFnSpace.zero.copy()
    lumpOp(zeroFn, lumpVec)
    return lumpVec.as_numpy.copy()


def make_velocity_ksp(petscMat):
    ksp = PETSc.KSP().create(comm=PETSc.COMM_WORLD)
    ksp.setOperators(petscMat)
    if PETSc.COMM_WORLD.size == 1:
        ksp.setType("preonly")              # direct solve (PETSc LU)
        ksp.getPC().setType("lu")
    else:
        ksp.setType("gmres")
        ksp.setTolerances(rtol=1e-10)
        ksp.setInitialGuessNonzero(True)
        ksp.getPC().setType("bjacobi")
    ksp.setErrorIfNotConverged(True)        # fail loudly, never pass NaN on
    ksp.setFromOptions()                    # allows e.g. -ksp_monitor
    ksp.setUp()
    return ksp


_matrices = {}   # the KSPs reference these matrices; keep them alive


def rebuild_solvers():
    """(Re)assemble matrices and solvers; returns the lumped mass vector."""
    global tentVelKSP
    _matrices["tent"] = dune.fem.assemble([tentVelBilinForm] + bcVel)
    tentVelKSP = make_velocity_ksp(_matrices["tent"].as_petsc)
    return build_lumped_mass()


def sync(df):
    """Refresh ghost entries after writing into a function through PETSc.

    KSP.solve only writes the entries a rank owns; without this, shared DOFs
    on the other ranks stay stale. Not needed on a single rank.
    """
    if PETSc.COMM_WORLD.size > 1:
        df.as_petsc.ghostUpdate()


def contact_lines():
    """x-positions of the left/right contact lines (phi = 0 on the bottom wall).

    Exact on one rank; in parallel a crossing between DOFs that live on
    different ranks can be missed.
    """
    xs = phiFnSpace.interpolate(x[0], name="x_dof").as_numpy
    ys = phiFnSpace.interpolate(x[1], name="y_dof").as_numpy
    wall = np.abs(ys) < 1e-8
    order = np.argsort(xs[wall])
    xw, pw = xs[wall][order], phi_n.as_numpy[wall][order]
    k = np.where(pw[:-1]*pw[1:] < 0)[0]
    xz = xw[k] - pw[k]*(xw[k+1] - xw[k])/(pw[k+1] - pw[k])
    return (comm.min(float(xz.min()) if len(xz) else np.inf),
            comm.max(float(xz.max()) if len(xz) else -np.inf))


mass_diag_local = rebuild_solvers()

if comm.rank == 0:
    print(f"dt = {dt}, steps = {numSteps}", flush=True)


#%% Time marching

t = 0.0
for n in range(numSteps):
    t += dt

    # right-hand sides for phi, mu
    phi_form_op(zeroFn, rhs_AC_fn)
    mu_form_op(zeroFn, rhs_Mu_fn)

    # Penalised velocity solve. The grad-div term in tentVelBilinForm
    # penalises div(u); pressure is not solved as a separate unknown.
    tentVelOp(zeroVelFn, rhsFnTentVel)
    tentVelKSP.solve(rhsFnTentVel.as_petsc, vel_nP1.as_petsc)
    sync(vel_nP1)

    # phi, mu (explicit, lumped mass)
    phi_nP1.as_numpy[:] = rhs_AC_fn.as_numpy / mass_diag_local + phi_n.as_numpy
    mu_n.as_numpy[:] = rhs_Mu_fn.as_numpy / mass_diag_local

    phi_n.assign(phi_nP1)
    vel_n.assign(vel_nP1)

    mass_n = dune.fem.integrate((phi_n + 1) / 2)
    if not np.isfinite(mass_n):
        raise RuntimeError(f"non-finite phase-field mass at step {n}")
    mass_diff.assign(float(mass_n - mass_init))

    if adaptEvery and n % adaptEvery == 0:
        adapt_to_interface(phi_n, all_fns)
        mass_diag_local = rebuild_solvers()

    if n % outEvery == 0:
        vel3.interpolate(ufl.as_vector([vel_n[0], vel_n[1], 0]))
        vel_mag = np.linalg.norm(vel3.as_numpy.reshape(-1, 3), axis=1)
        vmax = comm.max(float(vel_mag.max()))
        phimin = comm.min(float(phi_n.as_numpy.min()))
        phimax = comm.max(float(phi_n.as_numpy.max()))

        x_left, x_right = contact_lines()

        if comm.rank == 0:
            print(f"n={n} t={t:.4f} max|u|={vmax:.3e} "
                  f"mass_diff={mass_n - mass_init:.3e} "
                  f"phi=[{phimin:.3f},{phimax:.3f}] "
                  f"CL offset from x={L_x/2}: left={L_x/2 - x_left:.3f} "
                  f"right={x_right - L_x/2:.3f}", flush=True)

        mesh.writeVTK(os.path.join(outDirName, f"vel_{n:06d}"),
                      pointdata=[vel3])
        mesh.writeVTK(os.path.join(outDirName, f"phi_{n:06d}"),
                      pointdata=[phi_n])
