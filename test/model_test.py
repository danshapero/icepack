import irksome
from irksome import Dt
import firedrake
from firedrake import (
    Constant, inner, max_value, min_value, sym, grad, div, dx, ds, dS, jump
)
import ufl
import numpy as np
from icepack.models import (
    Model, equation, minimization_form, variational_form, get_test_function
)


description = r"""
The potential equation
$$\nabla\cdot u = f, \quad k^{-1}u + \nabla\phi = 0$$
"""
@minimization_form(outputs=["potential", "flux"], description=description)
def mixed_diffusion(*, potential, flux, conductivity, sources):
    φ, u = potential, flux
    k, f = conductivity, sources
    return (0.5 * inner(u, u) / k - φ * div(u) + f * φ) * dx


def test_mixed_diffusion_equation():
    assert set(mixed_diffusion.inputs) == {"conductivity", "sources"}
    assert set(mixed_diffusion.outputs) == {"potential", "flux"}

    mesh = firedrake.UnitDiskMesh(5)
    dg0 = firedrake.FiniteElement("DG", "triangle", 0)
    rt1 = firedrake.FiniteElement("RT", "triangle", 1)
    Q = firedrake.FunctionSpace(mesh, dg0)
    V = firedrake.FunctionSpace(mesh, rt1)
    Z = V * Q
    z = firedrake.Function(Z)
    u, φ = firedrake.split(z)

    k = Constant(1.0)
    f = Constant(1.0)
    F = mixed_diffusion.form(potential=φ, flux=u, conductivity=k, sources=f)
    firedrake.solve(F == 0, z)

    x, y = firedrake.SpatialCoordinate(mesh)
    exact = 0.25 * (1 - x**2 - y**2)
    u, φ = z.subfunctions
    relative_error = firedrake.norm(φ - exact) / firedrake.norm(exact)
    print(f"|φ - exact| / |exact|: {relative_error:.2f}")
    assert relative_error < 5e-2


def test_time_dependent_mixed_diffusion():
    @variational_form(outputs=["potential"])
    def time_derivative(*, potential):
        φ = potential
        ψ = get_test_function(φ)
        return -Dt(φ) * ψ * dx

    model = Model([time_derivative, mixed_diffusion])

    mesh = firedrake.UnitDiskMesh(5)
    dg0 = firedrake.FiniteElement("DG", "triangle", 0)
    rt1 = firedrake.FiniteElement("RT", "triangle", 1)
    Q = firedrake.FunctionSpace(mesh, dg0)
    V = firedrake.FunctionSpace(mesh, rt1)
    Z = V * Q
    z = firedrake.Function(Z)
    u, φ = firedrake.split(z)

    k = Constant(1.0)
    f = Constant(1.0)
    F = model.form(potential=φ, flux=u, conductivity=k, sources=f)

    method = irksome.BackwardEuler()
    t = Constant(0.0)
    timestep = 1e-2
    dt = Constant(timestep)
    stepper = irksome.TimeStepper(F, method, t, dt, z)
    final_time = 1.0
    num_steps = int(final_time / timestep)
    for step in range(num_steps):
        stepper.advance()


def test_solid_body_rotation():
    @variational_form(outputs=["concentration"])
    def transport(*, concentration, velocity, concentration_inflow, inflow_ids):
        ρ, u = concentration, velocity
        ρ_in = concentration_inflow

        ψ = get_test_function(ρ)

        F_cells = (Dt(ρ) * ψ - inner(ρ * u, grad(ψ))) * dx

        mesh = ufl.domain.extract_unique_domain(ρ)
        n = firedrake.FacetNormal(mesh)
        q = ρ * max_value(0, inner(u, n))
        F_facets = jump(q) * jump(ψ) * dS
        F_outflow = q * ψ * ds
        F_inflow = ρ_in * min_value(0, inner(u, n)) * ψ * ds(inflow_ids)

        return F_cells + F_facets + F_outflow + F_inflow

    @equation(output="velocity")
    def solid_body_rotation(*, position):
        x, y = position
        return firedrake.as_vector([-y, +x])

    mesh = firedrake.UnitDiskMesh(5)
    dg1 = firedrake.FiniteElement("DG", "triangle", 1)
    Q = firedrake.FunctionSpace(mesh, dg1, name="concentration")

    x = firedrake.SpatialCoordinate(mesh)
    ρ = firedrake.Function(Q)
    inputs = {
        "position": x,
        "inflow_ids": tuple(),
        "concentration_inflow": Constant(0.0),
    }

    ξ = Constant((0.25, 0.25))
    r = Constant(0.25)
    ρ_initial = firedrake.max_value(0, 1 - inner(x - ξ, x - ξ) / r**2)
    ρ.project(ρ_initial)

    model = Model(forms=[transport], equations=[solid_body_rotation])
    F = model.form(concentration=ρ, **inputs)

    method = irksome.BackwardEuler()
    t = Constant(0.0)
    final_time = 2 * np.pi
    num_steps = 64
    timestep = final_time / num_steps
    dt = Constant(timestep)
    solver = irksome.TimeStepper(F, method, t, dt, ρ)
    for step in range(num_steps):
        solver.advance()

    relative_error = firedrake.norm(ρ - ρ_initial) / firedrake.norm(ρ_initial)
    print(f"|ρ - initial| / |initial|: {relative_error:.2f}")
