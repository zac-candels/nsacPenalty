"""
2D droplet on a wall: Allen-Cahn phase field + penalty Navier-Stokes
with DUNE-FEM, advanced explicitly.

Velocity uses P2 elements (PETSc storage) with a lumped mass of area/6 per
node. phi and mu use a P1 lumped mass. Pressure is implicit in the penalty
term, p = -penaltyParameter * div(u).

Run:
    python nsAllenCahnPenalty.py
    mpirun -np N python nsAllenCahnPenalty.py
"""

import argparse
import os
import gc
import time
import datetime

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
import gc
import time
import resource

try:
    import psutil
    PROCESS = psutil.Process(os.getpid())
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


#%% Parameters

parser = argparse.ArgumentParser()
parser.add_argument("--M", type=float, default=1.0)
parser.add_argument("--penaltyParameter", type=float, default=1.0)
parser.add_argument("--thetaDeg", type=float, default=30.0)
args = parser.parse_args()

penaltyParameter = args.penaltyParameter
if penaltyParameter <= 0:
    raise ValueError("penaltyParameter must be positive.")

thetaDeg = args.thetaDeg
theta = args.thetaDeg * np.pi / 180
R0 = 2
L_x, L_y = 16, 4
xc, yc = L_x / 2, R0 - 0.6 * R0
interfaceThickness = 0.2
surfTen = 0.072

A = (3 * surfTen) / (2 * np.sqrt(2) * interfaceThickness)

kappa = (3 * surfTen * interfaceThickness) / (2 * np.sqrt(2))
M_tilde = args.M
nu = 0.1
eta_1 = 1
eta_2 = eta_1/50
rho_1 = 1
rho_2 = rho_1/2
beta_mass_diff = 0.01

useAMR = True
if useAMR:
    Nx, Ny, maxLevel = 8, 2, 7
else:
    Nx, Ny, maxLevel = 120, 40, 0

if comm.rank == 0:
    print("Nx = ", Nx, "Ny = ", Ny, "maxlevel = ", maxLevel)

Tfinal = 1500
dtFactor = 0.03 # with rho1/rho2 = 2, 0.03 is stable

adaptEvery = 2000   # set to 0 for a static mesh
outEvery = 1001     # progress line and VTK output
checkEvery = 100    # non-finite check


#%% Utility functions

def sync(df):
    """Forward-update ghost entries of a PETSc-backed function."""
    if comm.size > 1:
        df.as_petsc.ghostUpdate(
            addv=PETSc.InsertMode.INSERT_VALUES,
            mode=PETSc.ScatterMode.FORWARD)


def phi_init(xx):
    """Initial tanh profile of the droplet."""
    r = ufl.sqrt((xx[0] - xc)**2 + (xx[1] - yc)**2)
    return -ufl.tanh((r - R0) / (ufl.sqrt(2) * interfaceThickness))


def adapt_to_interface(phi, functions):
    marker = dune.fem.GridMarker(
        1 - phi**2,
        refineTolerance=0.1,
        coarsenTolerance=0.05,
        minLevel=0,
        maxLevel=maxLevel)
    dune.fem.gridAdapt(marker, functions)


def dune_to_petsc_local():
    """
    Map DUNE local velocity DOF indices to PETSc local indices (owned
    first, ghosts last) by matching node coordinates.
    """
    a = velNumpySpace.interpolate(
        ufl.SpatialCoordinate(velNumpySpace), name="xa").as_numpy
    fp = velFnSpace.interpolate(
        ufl.SpatialCoordinate(velFnSpace), name="xp")

    if comm.size > 1:
        sync(fp)
        with fp.as_petsc.localForm() as loc:
            b = loc.getArray(readonly=True).copy()
    else:
        b = fp.as_petsc.getArray(readonly=True).copy()

    def keys(v):
        return [tuple(p) for p in np.round(v.reshape(-1, 2), 10)]

    where = {k: i for i, k in enumerate(keys(b))}
    node = np.array([where[k] for k in keys(a)])
    perm = np.stack([2 * node, 2 * node + 1], axis=1).ravel()
    return perm.astype(PETSc.IntType)


def build_lumped_masses():
    """
    Assemble the P2 velocity lumped mass into velLumpFn and return the
    P1 phase-field lumped mass. Call again after every mesh adaptation.
    """
    vec = velLumpFn.as_petsc
    vec.set(0.0)

    mapper = velFnSpace.mapper()
    perm = dune_to_petsc_local()

    for element in mesh.elements:
        dofs = np.asarray(mapper(element), dtype=PETSc.IntType)
        values = np.full(
            len(dofs), element.geometry.volume / 6.0, dtype=PETSc.ScalarType)
        vec.setValuesLocal(
            perm[dofs], values, addv=PETSc.InsertMode.ADD_VALUES)

    vec.assemblyBegin()
    vec.assemblyEnd()

    phiLump = phiFnSpace.zero.copy()
    lumpOp(zeroFn, phiLump)
    return phiLump.as_numpy.copy()


def check_finite(step):
    """Stop all ranks together if any field contains NaN or Inf."""
    finite = all(
        np.isfinite(arr).all()
        for arr in (vel_n.as_petsc.getArray(readonly=True),
                    phi_n.as_numpy,
                    mu_n.as_numpy))
    if comm.min(int(finite)) == 0:
        raise RuntimeError(f"Non-finite values at step {step}")


def contact_lines():
    """
    Estimate x-positions of the left/right contact lines (phi = 0 on the
    bottom wall). In parallel, a crossing between DOFs on different ranks
    can be missed.
    """
    xs = phiFnSpace.interpolate(x[0], name="x_dof").as_numpy
    ys = phiFnSpace.interpolate(x[1], name="y_dof").as_numpy

    wall = np.abs(ys) < 1e-8
    order = np.argsort(xs[wall])
    xw = xs[wall][order]
    pw = phi_n.as_numpy[wall][order]

    k = np.where(pw[:-1] * pw[1:] < 0)[0]
    xz = xw[k] - pw[k] * (xw[k + 1] - xw[k]) / (pw[k + 1] - pw[k])

    return (comm.min(float(xz.min()) if len(xz) else np.inf),
            comm.max(float(xz.max()) if len(xz) else -np.inf))


#%% Memory monitoring

def get_memory_usage():
    """Return current process memory usage in MB."""

    if HAS_PSUTIL:
        mem = PROCESS.memory_info()
        return mem.rss / (1024**2)

    # Fallback for Linux (ru_maxrss is peak resident memory).
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def memory_report(step, label=""):
    """Print memory usage on each MPI rank."""

    mem = get_memory_usage()

    if comm.rank == 0:
        print(
            f"[MEMORY] Step={step:8d} "
            f"{label:20s} "
            f"Memory={mem:10.2f} MB",
            flush=True
        )

    return mem


def memory_warning(step, threshold=80):
    """Warn when process memory exceeds a specified threshold in GB."""

    mem = get_memory_usage()
    mem_gb = mem / 1024

    if mem_gb > threshold:
        print(
            f"[WARNING] Rank {comm.rank}: "
            f"Memory usage is {mem_gb:.2f} GB "
            f"at step {step}",
            flush=True
        )

#%% Mesh

domain = dune.grid.cartesianDomain([0.0, 0.0], [L_x, L_y], [Nx, Ny])
mesh = dune.fem.view.adaptiveLeafGridView(
    dune.alugrid.aluConformGrid(domain, lbMethod=9))
mesh.hierarchicalGrid.loadBalance()

# Smallest "longest edge" over the coarse elements.
h = np.inf
for element in mesh.elements:
    corners = np.asarray(element.geometry.corners)
    h = min(h, max(np.linalg.norm(a - b)
                   for i, a in enumerate(corners)
                   for b in corners[i + 1:]))
h = comm.min(float(h))

# Pre-refine around the initial interface.
if maxLevel > 0:
    tmpSpace = dune.fem.space.lagrange(mesh, order=1)
    xt = ufl.SpatialCoordinate(tmpSpace)
    phi_t = tmpSpace.interpolate(phi_init(xt), name="phi_t")

    for _ in range(maxLevel):
        adapt_to_interface(phi_t, [phi_t])
        phi_t.interpolate(phi_init(xt))


if useAMR:
    area_min = (L_x / Nx) * (L_y / Ny) / 2 / 2**maxLevel
    dt = dtFactor * area_min / (penaltyParameter + nu)     # 0.03 * h**2 / (lambda + nu)
else:
    dtFactor / penaltyParameter
numSteps = int(Tfinal / dt)


#%% Function spaces and discrete functions

velFnSpace = dune.fem.space.lagrange(
    mesh, order=2, dimRange=2, storage="petsc")
velNumpySpace = dune.fem.space.lagrange(mesh, order=2, dimRange=2)
phiFnSpace = dune.fem.space.lagrange(mesh, order=1)
vtkSpace = dune.fem.space.lagrange(mesh, order=1, dimRange=3)

n_vel = int(velFnSpace.size)
n_phi = int(phiFnSpace.size)
n_mu = n_phi

total_dofs = n_vel + n_phi + n_mu

if comm.rank == 0:
    print("\n===== Initial mesh DOF count =====", flush=True)
    print(f"Velocity (P2, 2 components): {n_vel:,}", flush=True)
    print(f"Phase field phi (P1):        {n_phi:,}", flush=True)
    print(f"Chemical potential mu (P1):  {n_mu:,}", flush=True)
    print("---------------------------------", flush=True)
    print(f"TOTAL DOFs:                  {total_dofs:,}", flush=True)
    print("=================================\n", flush=True)

velTrialFn = ufl.TrialFunction(velFnSpace)
velTestFn = ufl.TestFunction(velFnSpace)
phiTrialFn = ufl.TrialFunction(phiFnSpace)
phiTestFn = ufl.TestFunction(phiFnSpace)
x = ufl.SpatialCoordinate(phiFnSpace)

vel_n = velFnSpace.interpolate((0.0, 0.0), name="vel_n")
phi_n = phiFnSpace.interpolate(phi_init(x), name="phi_n")
rho = (1 + phi_n)*rho_1/2 + (1 - phi_n)*rho_2/2
eta =(1 + phi_n)*eta_1/2 + (1 - phi_n)*eta_2/2
mu_n = phiFnSpace.interpolate(0, name="mu_n")
rhoFn = velFnSpace.interpolate(
    ufl.as_vector([rho, rho]), name="rho")
vel3 = vtkSpace.interpolate(dune.ufl.Constant((0, 0, 0)), name="vel")

zeroVelFn = velFnSpace.zero.copy()
zeroFn = phiFnSpace.zero.copy()
rhsFnVel = velFnSpace.zero.copy()
rhs_AC_fn = phiFnSpace.zero.copy()
rhs_Mu_fn = phiFnSpace.zero.copy()
velLumpFn = velFnSpace.zero.copy(name="vel_lumped_mass")

mass_init = dune.fem.integrate((phi_n + 1) / 2)
mass_diff = dune.ufl.Constant(1e-9)


#%% Boundary conditions (no-slip on all four walls)

zeroVelocity = ufl.as_vector([0.0, 0.0])
bcVel = [
    DirichletBC(velFnSpace, zeroVelocity, x[0] <= 1e-8),
    DirichletBC(velFnSpace, zeroVelocity, L_x - x[0] <= 1e-8),
    DirichletBC(velFnSpace, zeroVelocity, x[1] <= 1e-8),
    DirichletBC(velFnSpace, zeroVelocity, L_y - x[1] <= 1e-8),
]


#%% Right-hand side forms



# Momentum increment (the mass term is added with the lumped diagonal).
vel_form = (
    -dt * rho * ufl.dot(ufl.dot(vel_n, ufl.nabla_grad(vel_n)), velTestFn) * ufl.dx
    - dt * phi_n * ufl.dot(ufl.grad(mu_n), velTestFn) * ufl.dx
    - dt * eta * ufl.inner(ufl.grad(vel_n) + ufl.grad(vel_n).T,
                           ufl.grad(velTestFn)) * ufl.dx
    - dt * penaltyParameter * ufl.div(vel_n) * ufl.div(velTestFn) * ufl.dx
)

# Phase-field increment.
AC_form = (
    -dt * phiTestFn * ufl.dot(vel_n, ufl.grad(phi_n)) * ufl.dx
    - dt * M_tilde * phiTestFn * mu_n * ufl.dx
    - beta_mass_diff * mass_diff
    * ufl.sqrt(ufl.dot(ufl.grad(phi_n), ufl.grad(phi_n))) * phiTestFn * ufl.dx
    - 0.5 * dt**2 * ufl.dot(vel_n, ufl.grad(phiTestFn))
    * ufl.dot(vel_n, ufl.grad(phi_n)) * ufl.dx
)

# Chemical potential, with the contact-angle term on the bottom wall.
mu_form = (
    A * phi_n * (phi_n**2 - 1) * phiTestFn * ufl.dx
    + kappa * ufl.dot(ufl.grad(phi_n), ufl.grad(phiTestFn)) * ufl.dx
    + kappa / (np.sqrt(2) * interfaceThickness) * np.cos(theta)
    * (phi_n**2 - 1) * phiTestFn * ufl.ds(3)
)


#%% Operators

velOp = dune.fem.operator.galerkin(
    [vel_form - ufl.dot(velTrialFn, velTestFn) * ufl.dx] + bcVel)
ACOp = dune.fem.operator.galerkin(
    AC_form - phiTrialFn * phiTestFn * ufl.dx)
muOp = dune.fem.operator.galerkin(
    mu_form - phiTrialFn * phiTestFn * ufl.dx)
lumpOp = dune.fem.operator.galerkin(
    1.0 * phiTestFn * ufl.dx - phiTrialFn * phiTestFn * ufl.dx)


#%% Initialisation

# Functions passed to the mesh adaptation.
all_fns = [vel_n, phi_n, mu_n, zeroVelFn, zeroFn,
           rhsFnVel, rhs_AC_fn, rhs_Mu_fn, velLumpFn]

phi_mass = build_lumped_masses()

outDirName = os.path.join(
    os.getcwd(),
    f"data_Nx{Nx}_Ny{Ny}_maxLevel{maxLevel}")
os.makedirs(outDirName, exist_ok=True)

if comm.rank == 0:
    print(f"dt = {dt}, steps = {numSteps}, ranks = {comm.size}", flush=True)


#%% Time marching

t = 0.0
travel = 0.0
lastAdapt = 0
for n in range(numSteps):

    # if n % 100 == 0:
    #     memory_report(n, "Before timestep")

    t += dt

    # All right-hand sides use the fields from the previous step.
    ACOp(zeroFn, rhs_AC_fn)
    muOp(zeroFn, rhs_Mu_fn)
    velOp(zeroVelFn, rhsFnVel)

    # Velocity: u_new = u + M^{-1} * increment
    rhs = rhsFnVel.as_petsc
    mass = velLumpFn.as_petsc
    velocity = vel_n.as_petsc
    rhoFn.interpolate(
    ufl.as_vector([rho, rho]))
    rhs.pointwiseDivide(rhs, velLumpFn.as_petsc)
    rhs.pointwiseDivide(rhs, rhoFn.as_petsc)
    velocity.axpy(1.0, rhs)
    sync(vel_n)

    # Phase field and chemical potential.
    phi_n.as_numpy[:] += rhs_AC_fn.as_numpy / phi_mass
    mu_n.as_numpy[:] = rhs_Mu_fn.as_numpy / phi_mass

    mass_n = dune.fem.integrate((phi_n + 1) / 2)
    mass_diff.assign(float(mass_n - mass_init))

    if n % checkEvery == 0:
        check_finite(n)

    U = vel_n.as_petsc.getArray(readonly=True)
    umax = comm.max(float(np.abs(U).max(initial=0.0)))
    travel += np.sqrt(2)*umax * dt # upper distance on distance moved by interface

    if n == 0 or travel > 0.2 or n - lastAdapt >= 2000:

        #memory_report(n, "Before adaptation")

        adapt_to_interface(phi_n, all_fns)

        sync(vel_n)

        phi_mass = build_lumped_masses()

        travel = 0.0
        lastAdapt = n

        #gc.collect()

        #memory_report(n, "After adaptation")

        if comm.rank == 0:
            print("Refinement event", flush=True)

    if n % outEvery == 0:
        vel3.interpolate(ufl.as_vector([vel_n[0], vel_n[1], 0]))
        speed = np.linalg.norm(vel3.as_numpy.reshape(-1, 3), axis=1)

        vmax = comm.max(float(speed.max()))
        phimin = comm.min(float(phi_n.as_numpy.min()))
        phimax = comm.max(float(phi_n.as_numpy.max()))
        x_left, x_right = contact_lines()

        if comm.rank == 0:
            print(
                f"n={n} t={t:.4f} max|u|={vmax:.3e} "
                f"mass_diff={mass_n - mass_init:.3e} "
                f"phi=[{phimin:.3f},{phimax:.3f}] "
                f"CL offset from x={L_x/2}: "
                f"left={L_x/2 - x_left:.3f} right={x_right - L_x/2:.3f}",
                flush=True)

        mesh.writeVTK(os.path.join(outDirName, f"vel_{n:06d}"),
                      pointdata=[vel3])
        mesh.writeVTK(os.path.join(outDirName, f"phi_{n:06d}"),
                      pointdata=[phi_n])