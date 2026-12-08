import numpy as np
import tqdm
import irksome
from irksome import Dt
import firedrake
from firedrake import (
    Constant, inner, max_value, min_value, grad, dx, ds, dS, avg, jump
)
import ufl
import icepack
from icepack.models import Model, equation, variational_form, get_test_function


mass_balance_description = r"""
The mass balance equation is a transport equation for the ice thickness $h$:
$$\frac{\partial h}{\partial t} + \nabla\cdot hu = \dot a$$
where $u$ is the depth-average ice velocity and $\dot a$ is the accumulation
minus ablation.
"""
@variational_form(outputs="thickness", description=mass_balance_description)
def mass_balance_form(*, thickness, velocity, accumulation):
    h, u, a = thickness, velocity, accumulation
    φ = get_test_function(h)
    return (Dt(h) * φ - h * inner(u, grad(φ)) - a * φ) * dx


shallow_ice_description = r"""
The shallow ice approximation is the exact solution for the depth-averaged
velocity of a power-law fluid assuming that the density and temperature are
constant and that the xz and yz components of the strain rate tensor are
dominant over the xx, xy, and yy components.
"""
@equation(output="velocity", description=shallow_ice_description)
def shallow_ice_velocity(
    *, thickness, surface, fluidity, density, gravity, flow_law_exponent,
):
    h, s, A, ρ, g, n = (
        thickness, surface, fluidity, density, gravity, flow_law_exponent
    )
    τ = -ρ * g * h * grad(s)
    return 2 * h * A / (n + 2) * τ**(n - 1) * τ


@equation(output="surface")
def surface_equation(*, thickness, bed):
    b, h = bed, thickness
    return b + h


model = Model([mass_balance_form], [shallow_ice_velocity, surface_equation])


def test_dome_problem():
    mesh = firedrake.UnitDiskMesh(4)
    radius = 250e3
    mesh.coordinates.dat.data[:] *= radius

    x = firedrake.SpatialCoordinate(mesh)

    cg1 = firedrake.FiniteElement("CG", "triangle", 1)
    Q = firedrake.FunctionSpace(mesh, cg1)
    h = firedrake.Function(Q)

    b = Constant(0.0)
    a = Constant(0.0)

    R = Constant(radius / 4)
    h_0 = Constant(1e3)
    h_expr = h_0 * max_value(0, 1 - inner(x, x) / R**2)
    h.interpolate(h_expr)
    print(firedrake.assemble(h * dx))

    T = Constant(268.15)
    A = icepack.rate_factor(T)

    ρ = Constant(icepack.constants.ice_density)
    g = Constant(icepack.constants.gravity)
    n = 3
    constants = {"fluidity": A, "density": ρ, "gravity": g, "flow_law_exponent": n}
    inputs = {"bed": b, "accumulation": 0.0}
    fields = {"thickness": h}
    F = model.form(**fields, **inputs, **constants)

    lower, upper = firedrake.Function(Q), firedrake.Function(Q)
    upper.assign(np.inf)
    params = {
        "stage_type": "value",
        "basis_type": "Bernstein",
        "bounds": ("stage", lower, upper),
        "form_compiler_parameters": {"quadrature_degree": 6},
        "solver_parameters": {
            "snes_type": "vinewtonrsls",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
            "snes_monitor": ":sia-test.log",
        },
    }
    method = irksome.BackwardEuler()
    t = Constant(0.0)
    final_time = 1000.0
    num_steps = 200
    timestep = final_time / num_steps
    dt = Constant(timestep)
    solver = irksome.TimeStepper(F, method, t, dt, h, **params)

    for step in tqdm.trange(num_steps):
        solver.advance()

    print(firedrake.assemble((h - h_expr) * dx) / firedrake.assemble(h_expr * dx))
