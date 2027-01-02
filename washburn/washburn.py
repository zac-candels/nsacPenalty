"""
2D capillary rise between two plates: Allen-Cahn phase field + penalty Navier-Stokes
with DUNE-FEM, advanced explicitly.

Velocity uses P2 elements (PETSc storage) with a lumped mass of area/6 per
node. phi and mu use a P1 lumped mass. Pressure is implicit in the penalty
term, p = -penaltyParameter * div(u).

Run:
    python capillaryRise.py
    mpirun -np N python capillaryRise.py
"""

import argparse
import os

os.environ["DUNE_LOG_LEVEL"] = "ERROR"

import gmsh
import numpy as np
import ufl
from mpi4py import MPI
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
parser.add_argument("--M", type=float, default=1.0)
parser.add_argument("--penaltyParameter", type=float, default=1.0)
parser.add_argument("--thetaTubeDeg", type=float, default=60.0)
parser.add_argument("--thetaOutDeg", type=float, default=90.0)
args = parser.parse_args()

penaltyParameter = args.penaltyParameter
if penaltyParameter <= 0:
    raise ValueError("penaltyParameter must be positive.")

# Contact angles, measured through the liquid (phi = +1)
cos_theta_tube = np.cos(np.radians(args.thetaTubeDeg))
cos_theta_out = np.cos(np.radians(args.thetaOutDeg))
interfaceThickness = 0.2
surfTen = 0.072

A = (3 * surfTen) / (2 * np.sqrt(2) * interfaceThickness)

kappa = (3 * surfTen * interfaceThickness) / (2 * np.sqrt(2))
M_tilde = args.M
eta_1 = 1
eta_2 = eta_1/50
rho_1 = 1
rho_2 = rho_1/1
beta_mass_diff = 0.01

# Geometry: box with a capillary tube (two solid plates)
L_x, L_y = 6, 8
liquid_level = L_y / 4          # initial free-surface height
tube_xc = L_x / 2
tube_gap = 1.5                  # inner width of the capillary
tube_wall = 0.3                 # plate thickness
tube_y0, tube_y1 = 0.6, 0.9*L_y       # bottom and top ends of the tube
assert tube_y0 < liquid_level < tube_y1, "tube must be partially immersed"

mesh_h = 3                    # coarse mesh size
maxLevel = 8                   # bisection levels at the interface

Tfinal = 1500

adaptEvery = 1000   # set to 0 for a static mesh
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
    """Flat liquid surface with the equilibrium tanh profile."""
    return ufl.tanh((liquid_level - xx[1]) / (ufl.sqrt(2) * interfaceThickness))


def make_mesh_file(fname):
    """Box with the two plates removed, meshed with gmsh."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("capillary")
    occ = gmsh.model.occ

    box = occ.addRectangle(0.0, 0.0, 0.0, L_x, L_y)
    plates = [
        (2, occ.addRectangle(x0, tube_y0, 0.0, tube_wall, tube_y1 - tube_y0))
        for x0 in (tube_xc - tube_gap / 2 - tube_wall, tube_xc + tube_gap / 2)]
    out, _ = occ.cut([(2, box)], plates)
    occ.synchronize()
    gmsh.model.addPhysicalGroup(2, [tag for dim, tag in out if dim == 2], 1)

    gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_h)
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.5 * mesh_h)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)   # format read by DUNE
    gmsh.option.setNumber("Mesh.Binary", 0)
    gmsh.model.mesh.generate(2)
    gmsh.write(fname)
    gmsh.finalize()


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
        return [tuple(p) for p in np.round(v.reshape(-1, 2), 8)]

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
    """Highest liquid DOF near the tube centre line."""
    xs = phiFnSpace.interpolate(x[0], name="x_dof").as_numpy
    ys = phiFnSpace.interpolate(x[1], name="y_dof").as_numpy
    liquid = ((np.abs(xs - tube_xc) < tube_gap / 4)
              & (ys > tube_y0) & (phi_n.as_numpy > 0))
    return comm.max(float(ys[liquid].max()) if liquid.any() else -np.inf)


#%% Mesh
dtFactor = 0.25 #dtFactor = 0.12 is stable.
outDirName = os.path.join(
    os.getcwd(), f"data_M{M_tilde}_dtFactor{dtFactor:.2g}_penaltyParam{penaltyParameter}_smallerSys")
os.makedirs(outDirName, exist_ok=True)

mshFile = os.path.join(outDirName, "capillary.msh")
if comm.rank == 0:
    make_mesh_file(mshFile)
MPI.COMM_WORLD.Barrier()

mesh = dune.fem.view.adaptiveLeafGridView(
    dune.alugrid.aluConformGrid(
        (reader.gmsh, mshFile), dimgrid=2, lbMethod=9))
mesh.hierarchicalGrid.loadBalance()

# Smallest altitude of the coarse triangles (controls the stable time step).
altitude = np.inf
for element in mesh.elements:
    corners = np.asarray(element.geometry.corners)
    longest = max(np.linalg.norm(a - b)
                  for i, a in enumerate(corners)
                  for b in corners[i + 1:])
    altitude = min(altitude, 2 * element.geometry.volume / longest)
altitude = comm.min(float(altitude))

# Pre-refine around the initial interface.
if maxLevel > 0:
    tmpSpace = dune.fem.space.lagrange(mesh, order=1)
    xt = ufl.SpatialCoordinate(tmpSpace)
    phi_t = tmpSpace.interpolate(phi_init(xt), name="phi_t")

    for _ in range(maxLevel):
        adapt_to_interface(phi_t, [phi_t])
        phi_t.interpolate(phi_init(xt))

# Two bisection levels halve the element size.
altitude_fine = altitude / 2**(maxLevel / 2)
dt = dtFactor * altitude_fine**2 / (penaltyParameter )
numSteps = int(Tfinal / dt)


#%% Function spaces and discrete functions

velFnSpace = dune.fem.space.lagrange(
    mesh, order=2, dimRange=2, storage="petsc")
velNumpySpace = dune.fem.space.lagrange(mesh, order=2, dimRange=2)
phiFnSpace = dune.fem.space.lagrange(mesh, order=1)
pfSpace = dune.fem.space.lagrange(mesh, order=1, dimRange = 2)
vtkSpace = dune.fem.space.lagrange(mesh, order=1, dimRange=3)

velTrialFn = ufl.TrialFunction(velFnSpace)
velTestFn = ufl.TestFunction(velFnSpace)
phiTrialFn = ufl.TrialFunction(phiFnSpace)
phiTestFn = ufl.TestFunction(phiFnSpace)
pfTrialFn = ufl.TrialFunction(pfSpace)
pfTestFn = ufl.TestFunction(pfSpace)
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
zeroPfFn = pfSpace.zero.copy()
rhsPfFn = pfSpace.zero.copy()
velLumpFn = velFnSpace.zero.copy(name="vel_lumped_mass")

mass_init = dune.fem.integrate((phi_n + 1) / 2)
mass_diff = dune.ufl.Constant(1e-9)


#%% Boundary conditions

# No-slip on the whole boundary: box walls and plates.
bcVel = [DirichletBC(velFnSpace, ufl.as_vector([0.0, 0.0]))]

# Contact angle: one value on the inner faces of the tube, another elsewhere.
inside_tube = ufl.conditional(
    ufl.And(abs(x[0] - tube_xc) < tube_gap / 2 + 1e-8,
            ufl.And(x[1] > tube_y0 - 1e-8, x[1] < tube_y1 + 1e-8)),
    1.0, 0.0)
cos_theta_wall = (inside_tube * cos_theta_tube
                  + (1.0 - inside_tube) * cos_theta_out)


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
    -dt * pfTestFn[0] * ufl.dot(vel_n, ufl.grad(phi_n)) * ufl.dx
    - dt * M_tilde * pfTestFn[0] * mu_n * ufl.dx
    - beta_mass_diff * mass_diff
    * ufl.sqrt(ufl.dot(ufl.grad(phi_n), ufl.grad(phi_n))) * pfTestFn[0] * ufl.dx
    - 0.5 * dt**2 * ufl.dot(vel_n, ufl.grad(pfTestFn[0]))
    * ufl.dot(vel_n, ufl.grad(phi_n)) * ufl.dx
)

# Chemical potential, with the contact-angle term on all solid boundaries.
mu_form = (
    A * phi_n * (phi_n**2 - 1) * pfTestFn[1] * ufl.dx
    + kappa * ufl.dot(ufl.grad(phi_n), ufl.grad(pfTestFn[1])) * ufl.dx
    + kappa / (np.sqrt(2) * interfaceThickness) * cos_theta_wall
    * (phi_n**2 - 1) * pfTestFn[1] * ufl.ds
)


#%% Operators

velOp = dune.fem.operator.galerkin(
    [vel_form - ufl.dot(velTrialFn, velTestFn) * ufl.dx] + bcVel)
# ACOp = dune.fem.operator.galerkin(
#     AC_form - phiTrialFn * phiTestFn * ufl.dx)
# muOp = dune.fem.operator.galerkin(
#     mu_form - phiTrialFn * phiTestFn * ufl.dx)
pfOp = dune.fem.operator.galerkin(
    AC_form + mu_form - ufl.dot(pfTrialFn, pfTestFn) * ufl.dx)
lumpOp = dune.fem.operator.galerkin(
    1.0 * phiTestFn * ufl.dx - phiTrialFn * phiTestFn * ufl.dx)


#%% Initialisation

# Functions passed to the mesh adaptation.
all_fns = [vel_n, phi_n, mu_n, zeroVelFn, zeroFn,
           rhsFnVel, zeroPfFn, rhsPfFn, velLumpFn]

phi_mass = build_lumped_masses()

if comm.rank == 0:
    print(f"dt = {dt}, steps = {numSteps}, ranks = {comm.size}", flush=True)


#%% Time marching

t = 0.0

for n in range(numSteps):

    t += dt

    # All right-hand sides use the fields from the previous step.
    #ACOp(zeroFn, rhs_AC_fn)
    #muOp(zeroFn, rhs_Mu_fn)
    pfOp(zeroPfFn, rhsPfFn)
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
    r = rhsPfFn.as_numpy.reshape(-1, 2)
    phi_n.as_numpy[:] += r[:, 0] / phi_mass
    mu_n.as_numpy[:] = r[:, 1] / phi_mass

    if n % 500 == 0:
        xs = phiFnSpace.interpolate(x[0], name="xw").as_numpy
        ys = phiFnSpace.interpolate(x[1], name="yw").as_numpy
        wall = ((np.abs(np.abs(xs - tube_xc) - tube_gap/2) < 1e-6)
                & (np.abs(ys - liquid_level) < 0.2))
        mu_wall = comm.min(float(mu_n.as_numpy[wall].min(initial=np.inf)))
        if comm.rank == 0:
            print(f"t per 5000 steps = {5000*dt:.3f}, "
                  f"min mu on inner walls = {mu_wall:.3e}", flush=True)

    mass_n = dune.fem.integrate((phi_n + 1) / 2)
    mass_diff.assign(float(mass_n - mass_init))

    if n % checkEvery == 0:
        check_finite(n)

    if adaptEvery and n % adaptEvery == 0:
        adapt_to_interface(phi_n, all_fns)
        sync(vel_n)
        phi_mass = build_lumped_masses()

    if n % outEvery == 0:
        vel3.interpolate(ufl.as_vector([vel_n[0], vel_n[1], 0]))
        speed = np.linalg.norm(vel3.as_numpy.reshape(-1, 3), axis=1)

        vmax = comm.max(float(speed.max()))
        phimin = comm.min(float(phi_n.as_numpy.min()))
        phimax = comm.max(float(phi_n.as_numpy.max()))
        h_men = meniscus_height()

        if comm.rank == 0:
            print(
                f"n={n} t={t:.4f} max|u|={vmax:.3e} "
                f"mass_diff={mass_n - mass_init:.3e} "
                f"phi=[{phimin:.3f},{phimax:.3f}] "
                f"meniscus height={h_men:.4f}",
                flush=True)

        mesh.writeVTK(os.path.join(outDirName, f"vel_{n:06d}"),
                      pointdata=[vel3])
        mesh.writeVTK(os.path.join(outDirName, f"phi_{n:06d}"),
                      pointdata=[phi_n])
