"""Verify JAX poromechanics against Terzaghi consolidation under a step load."""

import numpy as np
import ufl
from basix.ufl import element, mixed_element
from dolfinx import fem, mesh
from jaxmat.materials import MultiphysicsBehavior
from jaxmat.state import AbstractState, make_physics
from jaxmat.utils import initial_value
from mpi4py import MPI

from dolfinx_materials.jaxmat import JAXMaterial
from dolfinx_materials.quadrature_map import QuadratureMap
from dolfinx_materials.solvers import NonlinearMaterialProblem

MODULUS = 2.0
BIOT = 0.8
STORAGE = 0.18
MOBILITY = 0.5
LOAD = 1.0


class FluidState(AbstractState):
    fluid_mass: float = initial_value(0.0)


class LinearPoromechanics(MultiphysicsBehavior):
    physics = make_physics(
        "LinearPoromechanics",
        gradients={"strain": 0.0, "grad_p": 0.0},
        fluxes={"stress": 0.0, "fluid_flow": 0.0},
        external={"p": 0.0},
    )
    internal_type = FluidState

    def response(self, x, state, dt):
        stress = MODULUS * x.strain - BIOT * x.p
        fluid_flow = -MOBILITY * x.grad_p
        fluid_mass = BIOT * x.strain + STORAGE * x.p
        return (stress, fluid_flow), state.internal.update(
            fluid_mass=fluid_mass
        )


def test_jax_consolidation():
    domain = mesh.create_unit_interval(MPI.COMM_SELF, 40)
    cell = domain.basix_cell()
    displacement_element = element("Lagrange", cell, 2)
    pressure_element = element("Lagrange", cell, 1)
    V = fem.functionspace(
        domain, mixed_element([displacement_element, pressure_element])
    )
    solution = fem.Function(V)
    np.testing.assert_array_equal(solution.x.array, 0.0)
    u, p = ufl.split(solution)
    v, q = ufl.TestFunctions(V)
    trial = ufl.TrialFunction(V)

    base = mesh.locate_entities_boundary(
        domain, 0, lambda x: np.isclose(x[0], 0)
    )
    top = mesh.locate_entities_boundary(
        domain, 0, lambda x: np.isclose(x[0], 1)
    )
    markers = mesh.meshtags(domain, 0, top, np.ones_like(top))
    ds = ufl.Measure("ds", domain=domain, subdomain_data=markers)
    bcs = [
        fem.dirichletbc(
            np.asarray(0.0),
            fem.locate_dofs_topological(V.sub(0), 0, base),
            V.sub(0),
        ),
        fem.dirichletbc(
            np.asarray(0.0),
            fem.locate_dofs_topological(V.sub(1), 0, top),
            V.sub(1),
        ),
    ]

    # Start unloaded with zero displacement and excess pore pressure.
    # The fixed base is sealed, and the top is drained.
    qmap = QuadratureMap(domain, 4, JAXMaterial(LinearPoromechanics()))
    qmap.register_gradient("strain", u.dx(0))
    qmap.register_gradient("grad_p", p.dx(0))
    qmap.register_external_state_variable("p", p)
    stress, fluid_flow = qmap.fluxes["stress"], qmap.fluxes["fluid_flow"]
    fluid_mass = qmap.internal_state_variables["fluid_mass"]
    previous_mass = fluid_mass.copy()
    dt, steps = 0.0025, 40
    traction = fem.Constant(domain, 0.0)
    residual = (
        stress * v.dx(0)
        + (fluid_mass - previous_mass) * q
        - dt * fluid_flow * q.dx(0)
    ) * qmap.dx + traction * v * ds(1)
    jacobian = qmap.derivative(residual, solution, trial)
    qmap.update()
    qmap.advance()
    previous_mass.x.array[:] = fluid_mass.x.array
    np.testing.assert_array_equal(previous_mass.x.array, 0.0)

    problem = NonlinearMaterialProblem(
        qmap,
        residual,
        solution,
        J=jacobian,
        bcs=bcs,
        petsc_options_prefix="jax_consolidation_",
        petsc_options={
            "snes_type": "newtonls",
            "snes_atol": 1e-12,
            "ksp_type": "preonly",
            "pc_type": "lu",
        },
    )
    # Immediately after loading, zero fluid-fluid_mass change and stress = -LOAD
    # give the undrained pressure jump in the interior.
    coupled_storage = STORAGE + BIOT**2 / MODULUS
    undrained_pressure = BIOT * LOAD / (MODULUS * coupled_storage)
    traction.value = LOAD
    for step in range(steps):
        problem.solve()
        assert problem.solver.getConvergedReason() > 0
        previous_mass.x.array[:] = fluid_mass.x.array
        if step == 0:
            pressure = solution.sub(1).collapse()
            base_dof = fem.locate_dofs_topological(
                pressure.function_space, 0, base
            ).item()
            # At the first time step the drainage front is near the top.
            np.testing.assert_allclose(
                pressure.x.array[base_dof],
                undrained_pressure,
                rtol=5e-3,
                atol=0,
            )

    diffusivity = MOBILITY / coupled_storage
    modes = np.arange(8)
    wavenumbers = (modes + 0.5) * np.pi
    decay = np.exp(-diffusivity * wavenumbers**2 * steps * dt)
    x = ufl.SpatialCoordinate(domain)[0]
    exact_pressure = undrained_pressure * sum(
        float(2 * (-1.0) ** n * factor / k) * ufl.cos(float(k) * x)
        for n, k, factor in zip(modes, wavenumbers, decay, strict=True)
    )
    mean_pressure = undrained_pressure * np.sum(2 * decay / wavenumbers**2)
    exact_settlement = (LOAD - BIOT * mean_pressure) / MODULUS
    error_squared = fem.assemble_scalar(
        fem.form((p - exact_pressure) ** 2 * qmap.dx)
    )
    pressure_norm_squared = fem.assemble_scalar(
        fem.form(exact_pressure**2 * qmap.dx)
    )
    relative_pressure_error = np.sqrt(error_squared / pressure_norm_squared)
    displacement = solution.sub(0).collapse()
    top_dof = fem.locate_dofs_topological(
        displacement.function_space, 0, top
    ).item()

    # The comparison includes both spatial and backward-Euler error.
    assert relative_pressure_error < 5e-3, relative_pressure_error
    np.testing.assert_allclose(
        -displacement.x.array[top_dof], exact_settlement, rtol=5e-3, atol=0
    )
