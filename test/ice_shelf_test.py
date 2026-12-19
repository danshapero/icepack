import pytest
import numpy as np
import firedrake
from firedrake import Constant, as_vector
import icepack
from icepack.models import ice_shelf, Model
from icepack.constants import (
    ice_density as ρ_I,
    water_density as ρ_W,
    gravity as g,
    glen_flow_law as n,
)


def exact_solution(
    x,
    lx,
    *,
    velocity_in,
    thickness_in,
    thickness_change,
    ice_density,
    water_density,
    gravity,
    fluidity,
    flow_law_exponent,
):
    u_in, h_0, δh = velocity_in, thickness_in, thickness_change
    ρ_I, ρ_W, g = ice_density, water_density, gravity
    A, n = fluidity, flow_law_exponent

    ρ = ρ_I * (1 - ρ_I / ρ_W)
    h = h_0 - δh * x / lx

    P = ρ * g * h / 4
    P_0 = ρ * g * h_0 / 4
    δP = ρ * g * δh / 4

    return u_in + lx * A * (P_0**(n + 1) - P**(n + 1)) / ((n + 1) * δP)


constants = {
    "ice_density": icepack.constants.ice_density,
    "water_density": icepack.constants.water_density,
    "flow_law_exponent": icepack.constants.glen_flow_law,
    "gravity": icepack.constants.gravity,
    "fluidity": icepack.rate_factor(T=254.15),
}


solution_parameters = {
    "thickness_in": 500.0,
    "thickness_change": 100.0,
    "velocity_in": 100.0,
}


def linear_ice_shelf_test_case(variant, degree, nx, lx):
    mesh = firedrake.IntervalMesh(nx, lx)
    x, = firedrake.SpatialCoordinate(mesh)

    V = firedrake.VectorFunctionSpace(mesh, "CG", degree)
    Q = firedrake.FunctionSpace(mesh, "CG", 1)
    u_expr = exact_solution(x, lx, **constants, **solution_parameters)
    u_exact = firedrake.Function(V).interpolate(as_vector((u_expr,)))

    u_in = solution_parameters["velocity_in"]
    δu = u_in
    u_initial_expr = u_in + δu * x / lx

    h_0 = solution_parameters["thickness_in"]
    δh = solution_parameters["thickness_change"]
    h_expr = h_0 - δh / lx * x
    h = firedrake.Function(Q).interpolate(h_expr)
    fields = {"thickness": h}

    if variant == "primal":
        u = firedrake.Function(V)
        u.interpolate(as_vector((u_initial_expr,)))
        fields.update({"velocity": u})
        forms = [ice_shelf.viscous_power, ice_shelf.gravity_power]
        z = u
        spc = V
    elif variant == "dual":
        S = firedrake.TensorFunctionSpace(mesh, "DG", degree - 1, symmetry=True)
        Z = S * V
        z = firedrake.Function(Z)
        z.sub(1).interpolate(as_vector((u_initial_expr,)))
        M, u = firedrake.split(z)
        fields.update({"velocity": u, "membrane_stress": M})
        forms = [ice_shelf.viscous_power_dual, -ice_shelf.gravity_power]
        spc = Z.sub(1)

    model = Model(forms)
    F = model.form(**fields, **constants)
    bc = firedrake.DirichletBC(spc, Constant((u_in,)), [1])
    params = {"solver_parameters": {"snes_monitor": ":shallow-shelf-test.log"}}
    firedrake.solve(F == 0, z, bc, **params)

    if variant == "dual":
        M, u = z.subfunctions

    abs_error = icepack.norm(u - u_exact, norm_type="H1")
    norm = icepack.norm(u_exact, norm_type="H1")
    return abs_error / norm


@pytest.mark.parametrize("variant", ["primal", "dual"])
@pytest.mark.parametrize("degree", [1, 2, 3])
def test_linear_ice_shelf(variant, degree):
    lx = 20e3
    nxs = np.arange(16, 97 - 32 * (degree - 1), 4)
    errors = np.array(
        [linear_ice_shelf_test_case(variant, degree, nx, lx) for nx in nxs]
    )
    log_delta_x = np.log2(lx / nxs)
    log_error = np.log2(errors)
    slope, intercept = np.polyfit(log_delta_x, log_error, 1)

    print(f"log(error) ~= {slope:g} * log(dx) {intercept:+g}")
    assert slope > degree + 0.8
