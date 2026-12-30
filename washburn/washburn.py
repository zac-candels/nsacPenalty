"""
2D capillary rise: Allen-Cahn phase field + penalty Navier-Stokes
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

os.environ["DUNE_LOG_LEVEL"] = "ERROR"

import numpy as np
import gmsh
from mpi4py import MPI
import ufl
import dune
import dune.fem
import dune.grid
import dune.alugrid
from dune.ufl import DirichletBC
from dune.common import comm
from dune.grid import reader
from petsc4py import PETSc


#%% Parameters

parser = argparse.ArgumentParser()
parser.add_argument("--penaltyParameter", type=float, default=1.0)
parser.add_argument("--thetaDeg", type=float, default=60.0,
                    help="Contact angle (degrees) on the inner capillary faces.")
args = parser.parse_args()

penaltyParameter = args.penaltyParameter
if penaltyParameter <= 0:
    raise ValueError("penaltyParameter must be positive.")

thetaTube = args.thetaDeg * np.pi / 180
thetaOut = np.pi / 2
cosThetaTube = np.cos(thetaTube)
cosThetaOut = np.cos(thetaOut)
A = 0.15
kappa = 0.002
interfaceThickness = np.sqrt(kappa / A)
M_tilde = 1
nu = 0.1
beta_mass_diff = 0.01

L_x, L_y = 10.0, 10.0
liquid_level = L_y / 4
tube_xc = L_x / 2
tube_gap = 1.5
tube_wall = 0.3
tube_y0 = 0.6
tube_y1 = 8.0
mesh_h = 4.0
x_left = tube_xc - tube_gap / 2 - tube_wall
x_right = tube_xc + tube_gap / 2
assert tube_y0 < liquid_level < tube_y1

useAMR = True
if useAMR:
    Nx, Ny, maxLevel = 20, 5, 8
else:
    Nx, Ny, maxLevel = 120, 40, 0

Tfinal = 1500
dtFactor = 0.005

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
    """Initially liquid below a flat free surface at liquid_level."""
    return ufl.tanh(
        (liquid_level - xx[1]) / (ufl.sqrt(2) * interfaceThickness))


def adapt_to_interface(phi, functions):
    marker = dune.fem.GridMarker(
        1 - phi**2,
        refineTolerance=0.2,
        coarsenTolerance=0.1,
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


def meniscus_height():
    """Highest positive-phi degree of freedom in the capillary core."""
    xs = phiFnSpace.interpolate(x[0], name="x_dof").as_numpy
    ys = phiFnSpace.interpolate(x[1], name="y_dof").as_numpy
    liquid = ((np.abs(xs - tube_xc) < tube_gap / 4)
              & (ys > tube_y0) & (phi_n.as_numpy > 0))
    local_max = float(ys[liquid].max()) if np.any(liquid) else -np.inf
    return comm.max(local_max)


#%% Mesh: 10x10 box with the two capillary plates removed

def make_mesh_file(fname):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("capillary")
    occ = gmsh.model.occ

    box = occ.addRectangle(0.0, 0.0, 0.0, L_x, L_y)
    plate_l = occ.addRectangle(
        x_left, tube_y0, 0.0, tube_wall, tube_y1 - tube_y0)
    plate_r = occ.addRectangle(
        x_right, tube_y0, 0.0, tube_wall, tube_y1 - tube_y0)
    out, _ = occ.cut([(2, box)], [(2, plate_l), (2, plate_r)])
    occ.synchronize()

    surfaces = [tag for dim, tag in out if dim == 2]
    gmsh.model.addPhysicalGroup(2, surfaces, 1)
    gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_h)
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.5 * mesh_h)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.option.setNumber("Mesh.Binary", 0)
    gmsh.model.mesh.generate(2)
    gmsh.write(fname)
    gmsh.finalize()


mesh_dir = os.path.join(os.getcwd(), "capillary_mesh")
os.makedirs(mesh_dir, exist_ok=True)
mshFile = os.path.join(mesh_dir, "capillary.msh")
if comm.rank == 0:
    make_mesh_file(mshFile)
MPI.COMM_WORLD.Barrier()

mesh = dune.fem.view.adaptiveLeafGridView(
    dune.alugrid.aluConformGrid((reader.gmsh, mshFile), dimgrid=2, lbMethod=9))
mesh.hierarchicalGrid.loadBalance()

h = np.inf
min_element_area = np.inf
for element in mesh.elements:
    corners = np.asarray(element.geometry.corners)
    h = min(h, max(np.linalg.norm(a - b)
                   for i, a in enumerate(corners)
                   for b in corners[i + 1:]))
    min_element_area = min(min_element_area, element.geometry.volume)
h = comm.min(float(h))
min_element_area = comm.min(float(min_element_area))

if maxLevel > 0:
    tmpSpace = dune.fem.space.lagrange(mesh, order=1)
    xt = ufl.SpatialCoordinate(tmpSpace)
    phi_t = tmpSpace.interpolate(phi_init(xt), name="phi_t")
    for _ in range(maxLevel):
        adapt_to_interface(phi_t, [phi_t])
        phi_t.interpolate(phi_init(xt))

if useAMR:
    area_min = min_element_area / 2**maxLevel
    dt = 0.06 * area_min / (penaltyParameter + nu)
else:
    dt = dtFactor * h**2 / penaltyParameter
numSteps = int(Tfinal / dt)

#%% Function spaces and discrete functions

velFnSpace = dune.fem.space.lagrange(
    mesh, order=2, dimRange=2, storage="petsc")
velNumpySpace = dune.fem.space.lagrange(mesh, order=2, dimRange=2)
phiFnSpace = dune.fem.space.lagrange(mesh, order=1)
vtkSpace = dune.fem.space.lagrange(mesh, order=1, dimRange=3)

velTrialFn = ufl.TrialFunction(velFnSpace)
velTestFn = ufl.TestFunction(velFnSpace)
phiTrialFn = ufl.TrialFunction(phiFnSpace)
phiTestFn = ufl.TestFunction(phiFnSpace)
x = ufl.SpatialCoordinate(phiFnSpace)

vel_n = velFnSpace.interpolate((0.0, 0.0), name="vel_n")
phi_n = phiFnSpace.interpolate(phi_init(x), name="phi_n")
mu_n = phiFnSpace.interpolate(0, name="mu_n")
vel3 = vtkSpace.interpolate(dune.ufl.Constant((0, 0, 0)), name="vel")

zeroVelFn = velFnSpace.zero.copy()
zeroFn = phiFnSpace.zero.copy()
rhsFnVel = velFnSpace.zero.copy()
rhs_AC_fn = phiFnSpace.zero.copy()
rhs_Mu_fn = phiFnSpace.zero.copy()
velLumpFn = velFnSpace.zero.copy(name="vel_lumped_mass")

mass_init = dune.fem.integrate((phi_n + 1) / 2)
mass_diff = dune.ufl.Constant(1e-9)


#%% Boundary conditions (no-slip on the box and capillary solid walls)

zeroVelocity = ufl.as_vector([0.0, 0.0])
tol = 1e-8
on_outer_wall = ufl.Or(
    ufl.Or(x[0] <= tol, L_x - x[0] <= tol),
    ufl.Or(x[1] <= tol, L_y - x[1] <= tol))
on_plate_wall = ufl.Or(
    ufl.Or(
        ufl.And(abs(x[0] - x_left) <= tol,
                ufl.And(x[1] >= tube_y0 - tol, x[1] <= tube_y1 + tol)),
        ufl.And(abs(x[0] - (x_left + tube_wall)) <= tol,
                ufl.And(x[1] >= tube_y0 - tol, x[1] <= tube_y1 + tol))),
    ufl.Or(
        ufl.And(abs(x[0] - x_right) <= tol,
                ufl.And(x[1] >= tube_y0 - tol, x[1] <= tube_y1 + tol)),
        ufl.And(abs(x[0] - (x_right + tube_wall)) <= tol,
                ufl.And(x[1] >= tube_y0 - tol, x[1] <= tube_y1 + tol))))
on_plate_ends = ufl.Or(
    ufl.And(x[1] <= tube_y0 + tol,
            ufl.And(x[0] >= x_left - tol, x[0] <= x_left + tube_wall + tol)),
    ufl.And(x[1] >= tube_y1 - tol,
            ufl.And(x[0] >= x_left - tol, x[0] <= x_left + tube_wall + tol)))
on_plate_ends = ufl.Or(on_plate_ends, ufl.Or(
    ufl.And(x[1] <= tube_y0 + tol,
            ufl.And(x[0] >= x_right - tol, x[0] <= x_right + tube_wall + tol)),
    ufl.And(x[1] >= tube_y1 - tol,
            ufl.And(x[0] >= x_right - tol, x[0] <= x_right + tube_wall + tol))))
bcVel = [DirichletBC(
    velFnSpace, zeroVelocity,
    ufl.Or(on_outer_wall, ufl.Or(on_plate_wall, on_plate_ends)))]


#%% Right-hand side forms

# Momentum increment (the mass term is added with the lumped diagonal).
vel_form = (
    -dt * ufl.dot(ufl.dot(vel_n, ufl.nabla_grad(vel_n)), velTestFn) * ufl.dx
    - dt * phi_n * ufl.dot(ufl.grad(mu_n), velTestFn) * ufl.dx
    - dt * nu * ufl.inner(ufl.grad(vel_n), ufl.grad(velTestFn)) * ufl.dx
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

# Spatially varying wetting: thetaTube on inner capillary faces and
# 90 degrees elsewhere. The term is integrated over all solid boundaries.
inside_tube_wall = ufl.conditional(
    ufl.And(abs(x[0] - tube_xc) < tube_gap / 2 + tol,
            ufl.And(x[1] > tube_y0 - tol, x[1] < tube_y1 + tol)),
    1.0, 0.0)
cos_theta_wall = (inside_tube_wall * cosThetaTube
                  + (1.0 - inside_tube_wall) * cosThetaOut)
mu_form = (
    A * phi_n * (phi_n**2 - 1) * phiTestFn * ufl.dx
    + kappa * ufl.dot(ufl.grad(phi_n), ufl.grad(phiTestFn)) * ufl.dx
    + kappa / (np.sqrt(2) * interfaceThickness) * cos_theta_wall
    * (phi_n**2 - 1) * phiTestFn * ufl.ds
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
    f"capillary_dt{dt:.1g}_adaptEvery{adaptEvery}Steps_refinementLevel{maxLevel}_penaltyParam{penaltyParameter}")
os.makedirs(outDirName, exist_ok=True)

if comm.rank == 0:
    print(f"dt = {dt}, steps = {numSteps}, ranks = {comm.size}", flush=True)


#%% Time marching

t = 0.0
travel = 0.0
lastAdapt = 0
for n in range(numSteps):

    t += dt

    # All right-hand sides use the fields from the previous step.
    ACOp(zeroFn, rhs_AC_fn)
    muOp(zeroFn, rhs_Mu_fn)
    velOp(zeroVelFn, rhsFnVel)

    # Velocity: u_new = u + M^{-1} * increment
    rhs = rhsFnVel.as_petsc
    mass = velLumpFn.as_petsc
    velocity = vel_n.as_petsc
    rhs.pointwiseDivide(rhs, mass)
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

    if n == 0 or travel > 0.1 or n - lastAdapt >= 1000:
        adapt_to_interface(phi_n, all_fns)
        sync(vel_n)
        phi_mass = build_lumped_masses()
        travel = 0.0
        lastAdapt = n
        if comm.rank == 0:
            print("Refinement event")

    if n % outEvery == 0:
        vel3.interpolate(ufl.as_vector([vel_n[0], vel_n[1], 0]))
        speed = np.linalg.norm(vel3.as_numpy.reshape(-1, 3), axis=1)

        vmax = comm.max(float(speed.max()))
        phimin = comm.min(float(phi_n.as_numpy.min()))
        phimax = comm.max(float(phi_n.as_numpy.max()))
        h_meniscus = meniscus_height()

        if comm.rank == 0:
            print(
                f"n={n} t={t:.4f} max|u|={vmax:.3e} "
                f"mass_diff={mass_n - mass_init:.3e} "
                f"phi=[{phimin:.3f},{phimax:.3f}] "
                f"meniscus={h_meniscus:.4f}",
                flush=True)

        mesh.writeVTK(os.path.join(outDirName, f"vel_{n:06d}"),
                      pointdata=[vel3])
        mesh.writeVTK(os.path.join(outDirName, f"phi_{n:06d}"),
                      pointdata=[phi_n])