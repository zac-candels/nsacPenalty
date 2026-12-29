
"""
2D droplet on a wall: Allen-Cahn phase field + penalty Navier-Stokes
formulation with DUNE-FEM.

Velocity is advanced explicitly using a P2 triangular lumped mass matrix
and PETSc storage. The P2 lumped mass uses the six-point nodal quadrature
rule with weights 1/12 on the reference triangle.

phi and mu are advanced explicitly with a P1 lumped mass matrix.
Pressure is approximated diagnostically by p = -penaltyParameter * div(u);
no pressure Poisson equation or velocity-projection step is used.

Run:
    python nsfem_clean.py
    mpirun -np N python nsfem_clean.py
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
    parser.add_argument("--thetaDeg", type=float, default=30.0)

    return parser.parse_args()


args = parse_arguments()

penaltyParameter = args.penaltyParameter
theta_deg = float(args.thetaDeg)

if penaltyParameter <= 0:
    raise ValueError("penaltyParameter must be positive.")

R0 = 2
A = 1.5
kappa = 0.02
interfaceThickness = np.sqrt(kappa / A)
M_tilde = 1
theta = theta_deg * np.pi / 180
nu = 0.1

# Penalty coefficient in p = -penaltyParameter * div(u).
# Larger values enforce incompressibility more strongly but worsen conditioning.
# This is a starting value, not a universal optimum.

Tfinal = 1500

L_x = 16
L_y = 4

xc, yc = L_x / 2, R0 - 0.6 * R0

useAMR = True

if useAMR:
    Nx, Ny, maxLevel = 40, 10, 5
else:
    Nx, Ny, maxLevel = 120, 40, 0

# Re-adapt the mesh to the moving interface every adaptEvery steps.
# Set to zero for a static mesh.
adaptEvery = 0#1000
outEvery = 1001


#%% Utility functions

def sync(df):
    """
    Refresh ghost entries after writing through PETSc.

    This is a forward ghost update. It does NOT perform additive assembly;
    additive assembly is performed explicitly when constructing the
    lumped mass vector.
    """
    if PETSc.COMM_WORLD.size > 1:
        df.as_petsc.ghostUpdate()


def phi_init(xx):
    """Initial tanh profile of the droplet."""
    return -ufl.tanh( (ufl.sqrt( (xx[0] - xc)**2 + (xx[1] - yc)**2) - R0) / (ufl.sqrt(2) * interfaceThickness))


def adapt_to_interface(phi, functions):
    marker = dune.fem.GridMarker(
        1 - phi**2,
        refineTolerance=0.2,
        coarsenTolerance=0.1,
        minLevel=0,
        maxLevel=maxLevel
    )

    dune.fem.gridAdapt(marker, functions)


def build_p2_triangle_lumped_mass():
    """
    Assemble the P2 triangular lumped velocity mass using
    PETSc global DOF indices.

    Contributions from different MPI ranks are accumulated
    by PETSc during vector assembly.
    """
    lump = velFnSpace.zero.copy(name="vel_lumped_mass")
    lump_vec = lump.as_petsc

    # Clear the global vector.
    lump_vec.set(0.0)

    mapper = velFnSpace.mapper()

    for element in mesh.elements:

        # These are global DOF indices, not local array indices.
        dofs = np.asarray(
            mapper(element),
            dtype=PETSc.IntType
        )

        if len(dofs) != 12:
            raise RuntimeError(
                f"Expected 12 velocity DOFs on a P2 triangle, "
                f"received {len(dofs)}"
            )

        if np.any(dofs < 0) or np.any(dofs >= lump_vec.getSize()):
            raise RuntimeError(
                f"Invalid global DOF indices: "
                f"min={dofs.min()}, max={dofs.max()}, "
                f"global size={lump_vec.getSize()}"
            )

        area = float(element.geometry.volume)
        contribution = area / 6.0

        values = np.full(
            12,
            contribution,
            dtype=PETSc.ScalarType
        )

        # Add contributions, including those belonging to other ranks.
        lump_vec.setValues(
            dofs,
            values,
            addv=PETSc.InsertMode.ADD_VALUES
        )

    # Complete the distributed additive assembly.
    lump_vec.assemblyBegin()
    lump_vec.assemblyEnd()

    return lump


def build_lumped_mass():
    """
    Assemble the existing P1 phase-field lumped mass vector.
    """
    lumpVec = phiFnSpace.zero.copy()
    lumpOp(zeroFn, lumpVec)

    return lumpVec.as_numpy.copy()


def rebuild_solvers():
    """
    Rebuild both lumped mass vectors.

    This function is called initially and after mesh adaptation.
    """
    global velLumpFn

    new_lump = build_p2_triangle_lumped_mass()
    velLumpFn.assign(new_lump)

    # Check the newly assembled P2 velocity mass.
    mass_array = velLumpFn.as_petsc.getArray(readonly=True)

    local_min = float(np.min(mass_array))
    local_max = float(np.max(mass_array))
    local_sum = float(np.sum(mass_array))
    local_finite = bool(np.all(np.isfinite(mass_array)))

    # print(
    #     f"rank={comm.rank}: "
    #     f"mass min={local_min:.6e}, "
    #     f"max={local_max:.6e}, "
    #     f"sum={local_sum:.6e}, "
    #     f"finite={local_finite}",
    #     flush=True
    # )

    return build_lumped_mass()


def solve_velocity_lumped():
    """
    Apply the inverse diagonal P2 velocity mass matrix:

        u_new = M_lumped^{-1} * RHS

    No linear system solve is required.
    """
    rhs = rhsFnTentVel.as_petsc
    mass = velLumpFn.as_petsc
    solution = vel_nP1.as_petsc

    mass_array = velLumpFn.as_petsc.getArray(readonly=True)
    rhs_array = rhsFnTentVel.as_petsc.getArray(readonly=True)

    # if comm.rank == 0:
    #     print(
    #         "Before velocity division:",
    #         "mass min/max =", np.min(mass_array), np.max(mass_array),
    #         "RHS min/max =", np.min(rhs_array), np.max(rhs_array),
    #         "zero masses =", np.count_nonzero(mass_array <= 0.0),
    #         "nonfinite masses =", np.count_nonzero(~np.isfinite(mass_array))
    #     )

    solution.pointwiseDivide(rhs, mass)

    sync(vel_nP1)


def contact_lines():
    """
    Estimate x-positions of the left/right contact lines (phi = 0
    on the bottom wall).

    Exact on one rank. In parallel, a crossing between DOFs on
    different ranks can be missed.
    """
    xs = phiFnSpace.interpolate(x[0], name="x_dof").as_numpy
    ys = phiFnSpace.interpolate(x[1], name="y_dof").as_numpy

    wall = np.abs(ys) < 1e-8

    order = np.argsort(xs[wall])

    xw = xs[wall][order]
    pw = phi_n.as_numpy[wall][order]

    k = np.where(pw[:-1] * pw[1:] < 0)[0]

    xz = (
        xw[k] -
        pw[k] * (xw[k + 1] - xw[k]) /
        (pw[k + 1] - pw[k])
    )

    return (
        comm.min(float(xz.min()) if len(xz) else np.inf),
        comm.max(float(xz.max()) if len(xz) else -np.inf)
    )


#%% Mesh

domain = dune.grid.cartesianDomain(
    [0.0, 0.0],
    [L_x, L_y],
    [Nx, Ny]
)

mesh = dune.fem.view.adaptiveLeafGridView(
    dune.alugrid.aluConformGrid(
        domain,
        lbMethod=9
    )
)

mesh.hierarchicalGrid.loadBalance()

# Longest edge of the coarse mesh (before refinement).
h_min = np.inf

for element in mesh.elements:
    corners = np.asarray(element.geometry.corners)

    h_element = max(
        np.linalg.norm(a - b)
        for i, a in enumerate(corners)
        for b in corners[i + 1:])

    h_min = min(h_min, h_element)

h_min = comm.min(float(h_min))


# Pre-refine around the initial interface using a temporary P1 function.
if maxLevel > 0:

    tmpSpace = dune.fem.space.lagrange(
        mesh,
        order=1
    )

    xt = ufl.SpatialCoordinate(tmpSpace)

    phi_t = tmpSpace.interpolate(
        phi_init(xt),
        name="phi_t"
    )

    for _ in range(maxLevel):

        adapt_to_interface(phi_t, [phi_t])

        phi_t.interpolate(phi_init(xt))

dtFactor = 0.0025
# Time step tied to the finest mesh size.
if useAMR:
    h_min = h_min / 2**3
    dt = dtFactor * h_min / penaltyParameter
else:
    dt = dtFactor / penaltyParameter

beta_mass_diff = 0.01

numSteps = int(Tfinal / dt)


outDirName = os.path.join(
    os.getcwd(),
    f"testParallel_testLumping_dt{dtFactor:.1g}_penaltyParam{penaltyParameter}")

os.makedirs(outDirName, exist_ok=True)


#%% Function spaces

velFnSpace = dune.fem.space.lagrange(
    mesh,
    order=2,
    dimRange=2,
    storage="petsc")

phiFnSpace = dune.fem.space.lagrange(
    mesh,
    order=1)

# Diagnostic information about the vector-valued P2 mapper.
mapper = velFnSpace.mapper()
first_element = next(iter(mesh.elements))




velTrialFn = ufl.TrialFunction(velFnSpace)
velTestFn = ufl.TestFunction(velFnSpace)

phiTrialFn = ufl.TrialFunction(phiFnSpace)
phiTestFn = ufl.TestFunction(phiFnSpace)

V_vec3 = dune.fem.space.lagrange(
    mesh,
    order=1,
    dimRange=3)

vel3 = V_vec3.interpolate(
    dune.ufl.Constant((0, 0, 0)),
    name="vel")


#%% Discrete functions

x = ufl.SpatialCoordinate(phiFnSpace)

vel_n = velFnSpace.interpolate(
    (0.0, 0.0),
    "vel_n")

if comm.rank == 0:
    vel_petsc = vel_n.as_petsc

    print("Velocity PETSc global size:", vel_petsc.getSize())
    print("Velocity PETSc local size:", vel_petsc.getLocalSize())
    print("Velocity PETSc ownership range:", vel_petsc.getOwnershipRange())

    local_array = vel_petsc.getArray(readonly=True)
    print("Velocity PETSc local array shape:", local_array.shape)

    print("P2 local mapper indices:", mapper(first_element))
    print("P2 mapper length:", len(mapper(first_element)))

vel_nP1 = vel_n.copy(name="vel_nP1")

phi_n = phiFnSpace.interpolate(
    phi_init(x),
    name="phi_n")

phi_nP1 = phi_n.copy(name="phi_nP1")

mu_n = phiFnSpace.interpolate(
    0,
    "mu_n")

zeroVelFn = velFnSpace.zero.copy()
zeroFn = phiFnSpace.zero.copy()

rhsFnTentVel = velFnSpace.zero.copy()

rhs_AC_fn = phiFnSpace.zero.copy()
rhs_Mu_fn = phiFnSpace.zero.copy()

# P2 velocity lumped mass vector.
velLumpFn = velFnSpace.zero.copy(name="vel_lumped_mass")

# Initial phase-field mass.
mass_init = dune.fem.integrate((phi_n + 1) / 2)

mass_diff = dune.ufl.Constant(1e-9)


#%% Boundary conditions (no-slip on all four walls)

zeroVelocity = ufl.as_vector([0.0, 0.0])

bcVel = [
    DirichletBC(velFnSpace, zeroVelocity, x[0] <= 1e-8),

    DirichletBC(velFnSpace, zeroVelocity, L_x - x[0] <= 1e-8),

    DirichletBC(velFnSpace, zeroVelocity, x[1] <= 1e-8),

    DirichletBC(velFnSpace,zeroVelocity, L_y - x[1] <= 1e-8)
    ]


#%% Bilinear and linear forms

# Explicit momentum update.
#
# The only implicit-looking term is the mass matrix, which is not
# assembled as a consistent matrix. Its inverse is applied using
# the P2 lumped diagonal assembled above.

vel_mass_rhs = ufl.dot(vel_n, velTestFn)*ufl.dx

vel_advection_rhs = (-dt*ufl.dot(ufl.dot(vel_n, ufl.nabla_grad(vel_n)),velTestFn)*ufl.dx)

vel_capillary_rhs = (-dt*phi_n*ufl.dot(ufl.grad(mu_n), velTestFn)*ufl.dx)

vel_viscous_rhs = (-dt*nu*ufl.inner(ufl.grad(vel_n), ufl.grad(velTestFn))*ufl.dx)

vel_penalty_rhs = (-dt*penaltyParameter*ufl.div(vel_n)*ufl.div(velTestFn)*ufl.dx)

tentVelLinForm = (
    vel_advection_rhs
    + vel_capillary_rhs
    + vel_viscous_rhs
    + vel_penalty_rhs
)


# Increment only: phi_n is added back after the lumped-mass division.
lin_form_AC = (-dt * phiTestFn * ufl.dot(vel_n, ufl.grad(phi_n)) * ufl.dx       
    -dt * M_tilde * phiTestFn * mu_n * ufl.dx

    -beta_mass_diff * mass_diff* ufl.sqrt(ufl.dot(ufl.grad(phi_n),ufl.grad(phi_n))) * phiTestFn * ufl.dx

    -0.5 * dt**2* ufl.dot(vel_n,ufl.grad(phiTestFn))* ufl.dot(vel_n, ufl.grad(phi_n)) * ufl.dx)


lin_form_mu = (
    A * phi_n * (phi_n**2 - 1) * phiTestFn * ufl.dx + kappa * ufl.dot(ufl.grad(phi_n), ufl.grad(phiTestFn)) * ufl.dx

    + kappa / (np.sqrt(2) * interfaceThickness) * np.cos(theta)* (phi_n**2 - 1)* phiTestFn * ufl.ds(3)
)


#%% Operators (right-hand sides)

tentVelOp = dune.fem.operator.galerkin(
    [
        tentVelLinForm
        - ufl.dot(velTrialFn, velTestFn) * ufl.dx
    ] + bcVel)

phi_form_op = dune.fem.operator.galerkin(
    lin_form_AC
    - phiTrialFn * phiTestFn * ufl.dx)

mu_form_op = dune.fem.operator.galerkin(
    lin_form_mu
    - phiTrialFn * phiTestFn * ufl.dx)

# P1 phase-field lumped mass operator.
lumpOp = dune.fem.operator.galerkin(
    1.0 * phiTestFn * ufl.dx
    - phiTrialFn * phiTestFn * ufl.dx)


#%% Storage and mass assembly

# Functions that must survive mesh adaptation.
all_fns = [
    vel_n,
    vel_nP1,
    phi_n,
    phi_nP1,
    mu_n,
    zeroVelFn,
    zeroFn,
    rhsFnTentVel,
    velLumpFn,
    rhs_AC_fn,
    rhs_Mu_fn
]

# Build both lumped mass vectors on the initial mesh.
mass_diag_local = rebuild_solvers()

if comm.rank == 0:
    print(
        f"dt = {dt}, steps = {numSteps}",
        flush=True
    )


#%% Time marching

t = 0.0

for n in range(numSteps):

    t += dt

    if n % 500 == 0:
        phi_max = comm.max(float(np.max(np.abs(phi_n.as_numpy))))
        mu_max = comm.max(float(np.max(np.abs(mu_n.as_numpy))))

        if comm.rank == 0:
            print(
                f"step={n}: max|phi|={phi_max:.6e}, "
                f"max|mu|={mu_max:.6e}",
                flush=True
            )

    # Right-hand sides for phi and mu.
    phi_form_op(
        zeroFn,
        rhs_AC_fn
    )

    mu_form_op(
        zeroFn,
        rhs_Mu_fn
    )

    # Explicit momentum update using the P2 lumped mass.
    # Assemble the explicit force contributions.
    tentVelOp(
        zeroVelFn,
        rhsFnTentVel)

    # Add the correctly lumped mass contribution D * vel_n.
    mass = velLumpFn.as_petsc
    velocity = vel_n.as_petsc
    rhs = rhsFnTentVel.as_petsc

    mass_velocity = velocity.duplicate()
    mass_velocity.pointwiseMult(mass, velocity)

    rhs.axpy(1.0, mass_velocity)

    # Apply the inverse lumped mass.
    solve_velocity_lumped()

    rhs_array = rhsFnTentVel.as_petsc.getArray(readonly=True)

    rhs_max = float(np.max(np.abs(rhs_array)))
    rhs_finite = bool(np.all(np.isfinite(rhs_array)))

    if n % 500 == 0:
        if comm.rank == 0:
            print(
                f"step={n}: momentum RHS max={rhs_max:.6e}, "
                f"finite={rhs_finite}",
                flush=True
            )

    u_array = vel_nP1.as_petsc.getArray(readonly=True)

    u_max_local = float(np.max(np.abs(u_array)))
    u_max = comm.max(u_max_local)

    if n % 500 == 0:
        if comm.rank == 0:
            print(
                f"step={n}: max|u|={u_max:.6e}",
                flush=True
            )

    # Check velocity immediately after the momentum update.
    u_array = vel_nP1.as_petsc.getArray(readonly=True)

    if not np.all(np.isfinite(u_array)):
        raise RuntimeError(
            f"Non-finite velocity immediately after momentum update "
            f"at step {n}"
        )

    # Explicit phi and mu updates using the P1 lumped mass.
    phi_nP1.as_numpy[:] = (
        rhs_AC_fn.as_numpy / mass_diag_local
        + phi_n.as_numpy
    )

    mu_n.as_numpy[:] = (
        rhs_Mu_fn.as_numpy / mass_diag_local
    )

    # Advance solution.
    phi_n.assign(phi_nP1)
    vel_n.assign(vel_nP1)

    # Phase-field mass conservation diagnostic.
    mass_n = dune.fem.integrate((phi_n + 1) / 2)

    if not np.isfinite(mass_n):
        raise RuntimeError(
            f"Non-finite phase-field mass at step {n}"
        )

    mass_diff.assign(float(mass_n - mass_init))

    # Adaptive mesh refinement.
    if adaptEvery and n % adaptEvery == 0:

        adapt_to_interface(
            phi_n,
            all_fns
        )

        # Rebuild the P2 velocity and P1 phase-field lumped masses.
        mass_diag_local = rebuild_solvers()

    # Output.
    if n % outEvery == 0:

        vel3.interpolate(
            ufl.as_vector([
                vel_n[0],
                vel_n[1],
                0
            ])
        )

        vel_mag = np.linalg.norm(
            vel3.as_numpy.reshape(-1, 3),
            axis=1
        )

        vmax = comm.max(float(vel_mag.max()))

        phimin = comm.min(
            float(phi_n.as_numpy.min())
        )

        phimax = comm.max(
            float(phi_n.as_numpy.max())
        )

        x_left, x_right = contact_lines()

        
        if comm.rank == 0:
            print(
                f"n={n} t={t:.4f} "
                f"max|u|={vmax:.3e} "
                f"mass_diff={mass_n - mass_init:.3e} "
                f"phi=[{phimin:.3f},{phimax:.3f}] "
                f"CL offset from x={L_x/2}: "
                f"left={L_x/2 - x_left:.3f} "
                f"right={x_right - L_x/2:.3f}",
                flush=True
            )

        mesh.writeVTK(
            os.path.join(
                outDirName,
                f"vel_{n:06d}"
            ),
            pointdata=[vel3]
        )

        mesh.writeVTK(
            os.path.join(
                outDirName,
                f"phi_{n:06d}"
            ),
            pointdata=[phi_n]
        )