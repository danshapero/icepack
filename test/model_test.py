import irksome
from irksome import Dt
import firedrake
from firedrake import assemble, Constant, inner, grad, div, dx
import numpy as np
import pytest
from icepack.models import (
    Model,
    equation,
    minimization_form,
    variational_form,
    boundary_condition,
    rename,
    get_test_function,
    transport,
    IceShelf,
)
from icepack.models.model import MinimizationForm, ModelError


diffusion_description = r"""
The diffusion equation
$$-\nabla\cdot k\nabla\phi = f$$
"""
@minimization_form(outputs="potential", description=diffusion_description)
def diffusion(*, potential, conductivity, sources):
    φ = potential
    k, f = conductivity, sources
    return (0.5 * k * inner(grad(φ), grad(φ)) - f * φ) * dx


mixed_diffusion_description = r"""
The potential equation
$$\nabla\cdot u = f, \quad k^{-1}u + \nabla\phi = 0$$
"""
@minimization_form(
    outputs=["potential", "flux"], description=mixed_diffusion_description
)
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


@boundary_condition(output="potential", boundary="boundary_ids")
def potential_bc(*, potential_boundary):
    return potential_boundary


def test_boundary_conditions():
    r"""Check that we can prescribe simple fixed-value (Dirichlet) boundary
    conditions for a scalar problem"""
    mesh = firedrake.UnitDiskMesh(3)
    cg1 = firedrake.FiniteElement("CG", "triangle", 1)
    Q = firedrake.FunctionSpace(mesh, cg1)
    φ = firedrake.Function(Q)

    k = Constant(1.0)
    f = Constant(1.0)
    kw = {"potential": φ, "conductivity": k, "sources": f}

    F = diffusion.form(**kw)
    bc = potential_bc.bc(
        potential=φ, potential_boundary=Constant(0.0), boundary_ids=[1]
    )
    firedrake.solve(F == 0, φ, bcs=bc)

    x = firedrake.SpatialCoordinate(mesh)
    expr = (1 - inner(x, x)) / 4
    relative_error = firedrake.norm(φ - expr) / firedrake.norm(expr)
    print(f"Relative error: {relative_error:0.3f}")
    assert relative_error < 0.5


def test_model_boundary_conditions():
    r"""Check that a model makes the right form and BCs from the same fields,
    including when the boundary value comes from an equation"""
    @equation(output="potential_boundary")
    def boundary_value(*, position, slope):
        return slope * position[0]

    model = Model([diffusion], [boundary_value], [potential_bc])
    assert model.derived == ["potential_boundary"]
    assert "boundary_ids" in model.inputs

    mesh = firedrake.UnitSquareMesh(4, 4)
    Q = firedrake.FunctionSpace(mesh, "CG", 1)
    φ = firedrake.Function(Q)
    x = firedrake.SpatialCoordinate(mesh)
    fields = {
        "potential": φ,
        "conductivity": Constant(1.0),
        "sources": Constant(0.0),
        "position": x,
        "slope": Constant(2.0),
        "boundary_ids": (1, 2),
    }

    F = model.form(**fields)
    bcs = model.bcs(**fields)
    firedrake.solve(F == 0, φ, bcs=bcs)
    assert firedrake.norm(φ - 2 * x[0]) < 1e-8

    fields["boundary_ids"] = ()
    assert model.bcs(**fields) == []


def test_model_extension():
    base_model = Model([diffusion])
    model = base_model.extend(potential_bc)
    assert not ("boundary_ids" in base_model.inputs)
    assert "boundary_ids" in model.inputs


def test_mixed_model_boundary_conditions():
    r"""Check that BCs get applied to the right component of a mixed space and
    that boundary IDs are shared between forms and BCs"""
    @boundary_condition(output="velocity", boundary="inflow_ids")
    def velocity_bc(*, velocity_in):
        return velocity_in

    ice_shelf = IceShelf(variant="primal")
    model = Model(ice_shelf.forms, boundary_conditions=[velocity_bc])

    L = 20e3
    mesh = firedrake.SquareMesh(2, 2, L, diagonal="crossed")
    V = firedrake.VectorFunctionSpace(mesh, "CG", 2)
    Q = firedrake.FunctionSpace(mesh, "CG", 1)
    Z = V * Q
    z = firedrake.Function(Z)
    u, h = firedrake.split(z)
    fields = {
        "velocity": u,
        "thickness": h,
        "fluidity": Constant(100.0),
        "sources": Constant(0.0),
        "thickness_in": Constant(500.0),
        "velocity_in": Constant((100.0, 0.0)),
        "inflow_ids": (1,),
    }
    model.form(**fields)
    bc, = model.bcs(**fields)
    bc.apply(z)

    u, h = z.subfunctions
    error = u - fields["velocity_in"]
    assert assemble(inner(error, error) * firedrake.ds(1)) < 1e-12
    assert firedrake.norm(u) > 0
    assert firedrake.norm(h) == 0

    # The submodel has the velocity in an ordinary, not mixed, space
    submodel = model.submodel("velocity")
    v = firedrake.Function(V)
    bc, = submodel.bcs(**{**fields, "velocity": v, "thickness": Constant(1.0)})
    bc.apply(v)
    assert firedrake.norm(u - v) < 1e-10


def test_weighted_form():
    mesh = firedrake.UnitDiskMesh(5)
    cg1 = firedrake.FiniteElement("CG", "triangle", 1)
    Q = firedrake.FunctionSpace(mesh, cg1)
    φ = firedrake.Function(Q)
    kw = {"potential": φ, "conductivity": Constant(1.0), "sources": Constant(1.0)}

    w = Constant(2.0)
    G = assemble(diffusion.form(**kw)).riesz_representation()
    Gw = assemble((w * diffusion).form(**kw)).riesz_representation()
    assert firedrake.norm(w * G - Gw) / firedrake.norm(w * G) < 1e-12

    Gm = assemble((-diffusion).form(**kw)).riesz_representation()
    assert firedrake.norm(G + Gm) / firedrake.norm(G) < 1e-12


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
    @equation(output="velocity")
    def solid_body_rotation(*, position):
        x, y = position
        return firedrake.as_vector([-y, +x])

    mesh = firedrake.UnitDiskMesh(5)
    dg1 = firedrake.FiniteElement("DG", "triangle", 1)
    Q = firedrake.FunctionSpace(mesh, dg1, name="concentration")

    x = firedrake.SpatialCoordinate(mesh)
    ρ = firedrake.Function(Q)

    ξ = Constant((0.25, 0.25))
    r = Constant(0.25)
    ρ_initial = firedrake.max_value(0, 1 - inner(x - ξ, x - ξ) / r**2)
    ρ.project(ρ_initial)

    names = {"field": "concentration", "field_in": "concentration_in"}
    form = rename(transport.transport_form, "transport_form", **names)
    model = Model([form], equations=[solid_body_rotation])
    F = model.form(concentration=ρ, position=x, sources=0)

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


@minimization_form(outputs="flux", description="Dissipation")
def power(*, flux, fluidity, exponent):
    u, A, n = flux, fluidity, exponent
    return A / (n + 1) * inner(u, u) ** ((n + 1) / 2) * dx


@minimization_form(outputs=["potential", "flux"])
def balance(*, potential, flux, sources):
    φ, u, f = potential, flux, sources
    return (-φ * div(u) + f * φ) * dx


@equation(output="fluidity")
def rate_factor(*, temperature):
    return 2 * temperature


def test_rename_form():
    glen = rename(power, "glen", fluidity="glen_fluidity")
    assert isinstance(glen, MinimizationForm)
    assert glen.name == "glen"
    assert glen.inputs == ("glen_fluidity", "exponent")
    assert glen.outputs == ("flux",)
    assert glen.description == power.description

    # The original form is unchanged
    assert power.name == "power"
    assert power.inputs == ("fluidity", "exponent")


def test_rename_output():
    assert rename(balance, "balance_2", flux="q").outputs == ("potential", "q")


def test_rename_equation():
    rate = rename(rate_factor, "rate", fluidity="A", temperature="T")
    assert rate.output == "A"
    assert rate.inputs == ("T",)
    assert rate.evaluate(T=3) == 6


def test_rename_boundary_condition():
    names = {"potential": "φ", "potential_boundary": "φ_D", "boundary_ids": "ids"}
    bc = rename(potential_bc, "φ_bc", **names)
    assert bc.output == "φ"
    assert bc.boundary == "ids"
    assert bc.inputs == ("φ_D", "ids")

    mesh = firedrake.UnitSquareMesh(2, 2)
    φ = firedrake.Function(firedrake.FunctionSpace(mesh, "CG", 1))
    bc.bc(φ=φ, φ_D=Constant(1.0), ids=[1]).apply(φ)
    assert abs(assemble(φ * firedrake.ds(1)) - 1) < 1e-12


def test_swap_and_rename_twice():
    form = rename(power, "swapped", fluidity="exponent", exponent="fluidity")
    assert form.inputs == ("exponent", "fluidity")
    form = rename(form, "again", exponent="A", fluidity="n")
    assert form.inputs == ("A", "n")


def test_rename_errors():
    with pytest.raises(ModelError, match="no variables"):
        rename(power, "glen", fluidty="A")
    with pytest.raises(ModelError, match="merges"):
        rename(power, "glen", fluidity="exponent")
    with pytest.raises(ModelError, match="merges"):
        rename(power, "glen", fluidity="flux")


def test_composite_rheology():
    glen = rename(power, "glen", fluidity="A3", exponent="n3")
    newton = rename(power, "newton", fluidity="A1", exponent="n1")
    rate = rename(rate_factor, "glen_rate", fluidity="A3")
    model = Model([balance, glen, newton], [rate])
    assert set(model.inputs) == {"sources", "temperature", "A1", "n1", "n3"}
    assert model.derived == ["A3"]

    mesh = firedrake.UnitDiskMesh(5)
    rt1 = firedrake.FiniteElement("RT", "triangle", 1)
    dg0 = firedrake.FiniteElement("DG", "triangle", 0)
    V = firedrake.FunctionSpace(mesh, rt1)
    Q = firedrake.FunctionSpace(mesh, dg0)
    z = firedrake.Function(V * Q)
    x = firedrake.SpatialCoordinate(mesh)
    z.subfunctions[0].project(x / 2)
    u, φ = firedrake.split(z)

    F = model.form(
        flux=u,
        potential=φ,
        sources=Constant(1.0),
        temperature=Constant(4.0),
        A1=Constant(1.0),
        n1=1,
        n3=3,
    )
    parameters = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
    }
    firedrake.solve(F == 0, z, solver_parameters=parameters)

    # The flux is x / 2, so we can integrate the constitutive relation exactly
    r_2 = inner(x, x)
    exact = (1 - r_2) / 4 + 8 * (1 - r_2**2) / 32
    error = firedrake.norm(z.subfunctions[1] - exact) / firedrake.norm(exact)
    print(f"|φ - exact| / |exact|: {error:.3f}")
    assert error < 5e-2


def test_submodel():
    model = IceShelf(variant="primal")
    submodel = model.submodel("velocity")

    assert submodel.outputs == ["velocity"]
    inputs = ["thickness", "fluidity"]
    constants = ["flow_law_exponent", "gravity", "ice_density", "water_density"]
    assert set(submodel.inputs) == set(inputs + constants)

    model = IceShelf(variant="dual")
    submodel = model.submodel(["membrane_stress", "velocity"])
    assert submodel.outputs == ["membrane_stress", "velocity"]
    assert set(submodel.inputs) == set(inputs + constants)


def test_submodel_with_equation():
    @equation(output="sources")
    def smb_eqn(*, surface, ela, lapse_rate):
        return lapse_rate * (surface - ela)

    @equation(output="surface")
    def surface_eqn(*, thickness, ice_density, water_density):
        h, ρ_I, ρ_W = thickness, ice_density, water_density
        return (1 - ρ_I / ρ_W) * h

    ice_shelf = IceShelf(variant="primal")
    model = Model(ice_shelf.forms, [smb_eqn, surface_eqn])

    submodel = model.submodel("velocity")
    assert submodel.outputs == ["velocity"]
    inputs = ["thickness", "fluidity"]
    constants = ["flow_law_exponent", "gravity", "ice_density", "water_density"]
    assert set(submodel.inputs) == set(inputs + constants)
