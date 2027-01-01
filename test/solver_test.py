import irksome
from irksome import Dt
import firedrake
from firedrake import Constant, as_vector, inner, grad, sym, dx
import numpy as np
import scipy
import pytest
import icepack
from icepack.models import (
    IceShelf,
    LowerBound,
    MassBalance,
    Model,
    boundary_condition,
    get_test_function,
    minimization_form,
    variational_form,
)
from icepack.models.model import ModelError
from icepack.models.viscosity import membrane_stress


@minimization_form(outputs="potential")
def diffusion(*, potential, conductivity, sources):
    φ, k, f = potential, conductivity, sources
    return (0.5 * k * inner(grad(φ), grad(φ)) - f * φ) * dx


@variational_form(outputs="potential")
def storage(*, potential):
    φ = potential
    ψ = get_test_function(φ)
    return Dt(φ) * ψ * dx


@boundary_condition(output="potential", boundary="boundary_ids")
def potential_bc(*, potential_boundary):
    return potential_boundary


@boundary_condition(output="velocity", boundary="inflow_ids")
def velocity_bc(*, velocity_in):
    return velocity_in


direct = {"pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}
tight = {"snes_rtol": 1e-12, "snes_atol": 1e-10, "snes_stol": 0.0}


def relative_error(q, q_exact):
    return firedrake.norm(q - q_exact) / firedrake.norm(q_exact)


def test_steady():
    mesh = firedrake.UnitSquareMesh(8, 8)
    Q = firedrake.FunctionSpace(mesh, "CG", 2)
    φ = firedrake.Function(Q)
    x, y = firedrake.SpatialCoordinate(mesh)
    outputs = {"potential": φ}
    inputs = {
        "conductivity": Constant(1.0),
        "sources": Constant(2.0),
        "potential_boundary": Constant(1.0),
        "boundary_ids": (1, 2),
    }

    model = Model([diffusion], [], [potential_bc])
    solver = icepack.Solver(model, outputs | inputs)
    assert isinstance(solver, firedrake.NonlinearVariationalSolver)
    solver.solve()
    assert relative_error(φ, 1 + x * (1 - x)) < 1e-8


def test_time_dependent():
    r"""Check the solution when the boundary values depend on time and we change
    the timestep"""
    mesh = firedrake.UnitSquareMesh(4, 4)
    Q = firedrake.FunctionSpace(mesh, "CG", 2)
    φ = firedrake.Function(Q)
    x = firedrake.SpatialCoordinate(mesh)[0]
    t = Constant(0.5)
    exact = t * (1 + x)
    φ.interpolate(exact)
    outputs = {"potential": φ}
    inputs = {
        "conductivity": Constant(1.0),
        "sources": 1 + x,
        "potential_boundary": exact,
        "boundary_ids": (1, 2),
    }

    model = Model([storage, diffusion], [], [potential_bc])
    dt = Constant(0.25)
    solver = icepack.Solver(model, outputs | inputs, timestep=dt, time=t)
    for timestep in (0.25, 0.25, 0.5):
        dt.assign(timestep)
        solver.advance()
        t.assign(float(t) + timestep)

    assert abs(float(t) - 1.5) < 1e-12
    assert relative_error(φ, exact) < 1e-8


def test_obstacle():
    r"""Check that we reproduce a solution to the obstacle problem when we
    apply bounds constraints

    Here we use the lower obstacle function `max_value(0, 1 - r^2 / R^2)`
    where `r` is the distance to the origin and `R` is a fixed radius which
    is less than the radius of the disk. Inside the contact set, the solution
    is equal to the obstacle function. Outside the contact set, it is a
    radially-symmetric harmonic function. The only radially symmetric harmonic
    functions are the constants and `ln r`.
    """
    mesh = firedrake.UnitDiskMesh(4)
    Q = firedrake.FunctionSpace(mesh, "CG", 1)
    φ = firedrake.Function(Q)

    x = firedrake.SpatialCoordinate(mesh)
    R = 0.5
    r = Constant(R)
    obstacle_expr = firedrake.max_value(0, 1 - inner(x, x) / r**2)
    φ_obstacle = firedrake.Function(Q).interpolate(obstacle_expr)

    bounds = LowerBound("potential", "potential_obstacle")
    model = Model([diffusion], [], [potential_bc], [bounds])
    outputs = {"potential": φ}
    inputs = {
        "conductivity": Constant(1.0),
        "sources": Constant(0.0),
        "potential_boundary": 0.0,
        "potential_obstacle": φ_obstacle,
        "boundary_ids": (1,)
    }
    solver = icepack.Solver(model, outputs | inputs)
    solver.solve()

    A = R / np.sqrt(-scipy.special.lambertw(-R**2 / np.e, -1).real)
    a = Constant(A)
    φ_expr = firedrake.conditional(
        inner(x, x) <= a**2,
        obstacle_expr,
        -a**2 / r**2 * firedrake.ln(inner(x, x)),
    )

    error = relative_error(φ, φ_expr)
    print(f"|φ - exact| / |exact|: {error:0.3f}")
    assert error < 1e-2


def ice_shelf(variant):
    r"""Return the state, outputs, and inputs of an ice shelf where the fields
    that the momentum balance solves for aren't next to each other"""
    lx, ly = 20e3, 20e3
    mesh = firedrake.RectangleMesh(8, 8, lx, ly)
    x = firedrake.SpatialCoordinate(mesh)[0]
    V = firedrake.VectorFunctionSpace(mesh, "CG", 1)
    Q = firedrake.FunctionSpace(mesh, "CG", 1)
    if variant == "primal":
        spaces, names = [Q, V], ["thickness", "velocity"]
    else:
        S = firedrake.TensorFunctionSpace(mesh, "DG", 0, symmetry=True)
        spaces, names = [V, Q, S], ["velocity", "thickness", "membrane_stress"]

    z = firedrake.Function(firedrake.MixedFunctionSpace(spaces))
    u_expr = as_vector((100 + 100 * x / lx, 0))
    z.sub(names.index("velocity")).interpolate(u_expr)
    z.sub(names.index("thickness")).interpolate(500 - 100 * x / lx)
    A = icepack.rate_factor(Constant(254.15))
    if variant == "dual":
        # The linearized problem is singular if the membrane stress is zero
        M_expr = membrane_stress(strain_rate=sym(grad(u_expr)), fluidity=A)
        z.sub(names.index("membrane_stress")).interpolate(M_expr)

    outputs = dict(zip(names, firedrake.split(z)))
    inputs = {
        "fluidity": A,
        "velocity_in": Constant((100.0, 0.0)),
        "thickness_in": Constant(500.0),
        "sources": Constant(0.0),
        "inflow_ids": (1,),
    }
    return z, outputs, inputs


def momentum_only_velocity(variant, z, outputs, inputs):
    r"""Solve for the velocity on a space that doesn't include the thickness"""
    names = [name for name in outputs if name != "thickness"]
    values = dict(zip(outputs, z.subfunctions))
    mesh = values["thickness"].function_space().mesh()
    spaces = [
        firedrake.FunctionSpace(mesh, values[name].ufl_element()) for name in names
    ]
    is_mixed = len(spaces) > 1
    W = firedrake.MixedFunctionSpace(spaces) if is_mixed else spaces[0]
    w = firedrake.Function(W)
    for w_i, name in zip(w.subfunctions, names):
        w_i.interpolate(values[name])

    h = values["thickness"].copy(deepcopy=True)
    components = firedrake.split(w) if is_mixed else (w,)
    fields = {**inputs, "thickness": h, **dict(zip(names, components))}
    model = IceShelf(variant=variant) + velocity_bc
    F, bcs = model.form(**fields), model.bcs(**fields)
    firedrake.solve(F == 0, w, bcs=bcs, solver_parameters={**direct, **tight})
    return w.subfunctions[names.index("velocity")]


@pytest.mark.parametrize("variant", ["primal", "dual"])
@pytest.mark.parametrize("thickness_in_outputs", [True, False])
def test_partial_steady(variant, thickness_in_outputs):
    r"""Check that solving for only the momentum balance on a mixed space gives
    the same velocity as if the thickness weren't there, and doesn't change the
    thickness"""
    z, outputs, inputs = ice_shelf(variant)
    u_exact = momentum_only_velocity(variant, z, outputs, inputs)
    names = list(outputs)
    u, h = (z.sub(names.index(name)) for name in ("velocity", "thickness"))
    h_initial, u_initial = h.copy(deepcopy=True), u.copy(deepcopy=True)
    if not thickness_in_outputs:
        inputs["thickness"] = outputs.pop("thickness")

    model = IceShelf(variant=variant) + velocity_bc
    kw = {"solver_parameters": {**direct, **tight}}
    solver = icepack.Solver(model, outputs | inputs, **kw)
    assert isinstance(solver, firedrake.NonlinearVariationalSolver)
    solver.solve()
    assert relative_error(u_initial, u_exact) > 1e-3
    assert relative_error(u, u_exact) < 1e-8
    assert np.array_equal(h.dat.data_ro, h_initial.dat.data_ro)


def test_steady_vector():
    r"""Check solving for a vector field that isn't part of a mixed function"""
    z, outputs, inputs = ice_shelf("primal")
    u_exact = momentum_only_velocity("primal", z, outputs, inputs)
    h, u_initial = z.subfunctions
    V = firedrake.VectorFunctionSpace(h.function_space().mesh(), "CG", 1)
    u = firedrake.Function(V).interpolate(u_initial)
    model = IceShelf(variant="primal") + velocity_bc
    fields = {"velocity": u, "thickness": h} | inputs
    kw = {"solver_parameters": {**direct, **tight}}
    solver = icepack.Solver(model, fields, **kw)
    solver.solve()
    assert relative_error(u, u_exact) < 1e-10


@pytest.mark.parametrize(
    "parameters",
    [
        {},
        {"pc_type": "jacobi"},
        {"ksp_type": "cg", "ksp_rtol": 1e-8, "pc": {"type": "gamg"}},
    ],
)
def test_partial_linear_solvers(parameters):
    r"""Check that the user's options reach the linear solver for the active
    fields, and that iterative methods iterate"""
    z, outputs, inputs = ice_shelf("primal")
    u_exact = momentum_only_velocity("primal", z, outputs, inputs)
    model = IceShelf(variant="primal") + velocity_bc
    params = {**parameters, **tight, "snes_rtol": 1e-8}
    solver = icepack.Solver(model, outputs | inputs, solver_parameters=params)
    solver.solve()
    assert relative_error(z.sub(1), u_exact) < 1e-6


@pytest.mark.parametrize(
    "method, problem_parameters",
    [
        (irksome.BackwardEuler(), {}),
        (irksome.BackwardEuler(), {"stage_type": "value"}),
        (irksome.RadauIIA(2), {}),
        (irksome.RadauIIA(2), {"stage_type": "value"}),
        (irksome.RadauIIA(2), {"stage_type": "value", "basis_type": "Bernstein"}),
    ],
)
def test_partial_time_dependent(method, problem_parameters):
    r"""Check that solving for only the mass balance on a mixed space gives the
    same thickness as if the velocity weren't there, including when we change
    the velocity after making the solver"""
    z, outputs, inputs = ice_shelf("primal")
    h, u = z.subfunctions
    mesh = h.function_space().mesh()
    H = firedrake.Function(firedrake.FunctionSpace(mesh, "CG", 1)).interpolate(h)
    U = firedrake.Function(firedrake.VectorFunctionSpace(mesh, "CG", 1))

    kw = {
        "method": method,
        "timestep": Constant(5.0),
        "problem_parameters": problem_parameters,
        "solver_parameters": {**direct, **tight},
    }
    model = MassBalance()
    solver = icepack.Solver(model, outputs | inputs, **kw)
    fields = {"thickness": H, "velocity": U, **inputs}
    reference = icepack.Solver(model, fields, **kw)

    x, y = firedrake.SpatialCoordinate(mesh)
    for speed in (100.0, 400.0, 50.0):
        for velocity in (u, U):
            velocity.interpolate(as_vector((speed * (1 + x / 20e3), 0)))
        solver.advance()
        reference.advance()
        assert relative_error(u, U) < 1e-12
        assert relative_error(h, H) < 1e-9


def test_partial_bounds():
    r"""Check that keeping the thickness positive when solving for only the mass
    balance on a mixed space is the same as if the velocity weren't there"""
    mesh = firedrake.UnitSquareMesh(8, 8)
    Q = firedrake.FunctionSpace(mesh, "CG", 1)
    V = firedrake.VectorFunctionSpace(mesh, "CG", 1)
    x = firedrake.SpatialCoordinate(mesh)[0]
    H = firedrake.Function(Q).interpolate(1 - x / 2)
    U = firedrake.Function(V).interpolate(as_vector((1 + x, 0)))
    z = firedrake.Function(V * Q)
    z.sub(0).assign(U)
    z.sub(1).assign(H)
    inputs = {
        "sources": Constant(-2.0),
        "thickness_in": Constant(1.0),
        "inflow_ids": (1,),
    }

    def make_solver(outputs, inputs, lower, snes_type):
        upper = firedrake.Function(lower.function_space()).assign(np.inf)
        bounds = ("stage", lower, upper)
        model = MassBalance()
        tols = {"snes_rtol": 1e-12, "snes_atol": 1e-12}
        kw = {
            "problem_parameters": {"stage_type": "value", "bounds": bounds},
            "solver_parameters": {**direct, **tols, "snes_type": snes_type},
        }
        return icepack.Solver(model, outputs | inputs, timestep=0.1, **kw)

    lower = firedrake.Function(V * Q)
    lower.sub(0).assign(-np.inf)
    u, h = firedrake.split(z)
    outputs = {"velocity": u, "thickness": h}
    solver = make_solver(outputs, inputs, lower, "vinewtonssls")
    lower_h = firedrake.Function(Q)
    outputs_h, inputs_h = {"thickness": H}, {**inputs, "velocity": U}
    reference = make_solver(outputs_h, inputs_h, lower_h, "vinewtonrsls")
    for step in range(4):
        solver.advance()
        reference.advance()

    num_zeros = np.sum(H.dat.data_ro < 1e-12)
    assert 0 < num_zeros < len(H.dat.data_ro)
    assert relative_error(z.sub(1), H) < 1e-10
    assert np.array_equal(z.sub(0).dat.data_ro, U.dat.data_ro)

    with pytest.raises(NotImplementedError, match="vinewtonrsls"):
        make_solver(outputs, inputs, lower, "vinewtonrsls")


def test_coupled_after_partial():
    r"""Use the same fields for an initial momentum solve and then the coupled
    problem, where both solvers are made before solving anything"""
    z, outputs, inputs = ice_shelf("primal")
    momentum_balance = IceShelf(variant="primal") + velocity_bc
    model = momentum_balance + MassBalance()
    kw = {"solver_parameters": {**direct, **tight}}
    initial_solver = icepack.Solver(momentum_balance, outputs | inputs, **kw)
    solver = icepack.Solver(model, outputs | inputs, timestep=2.0, **kw)
    initial_solver.solve()

    z_exact = z.copy(deepcopy=True)
    fields = {**inputs, **dict(zip(outputs, firedrake.split(z_exact)))}
    stepper = irksome.TimeStepper(
        model.form(**fields),
        irksome.BackwardEuler(),
        Constant(0.0),
        Constant(2.0),
        z_exact,
        bcs=model.bcs(**fields),
        **kw,
    )
    for step in range(3):
        solver.advance()
        stepper.advance()

    for q, q_exact in zip(z.subfunctions, z_exact.subfunctions):
        assert relative_error(q, q_exact) < 1e-10


def test_errors():
    z, outputs, inputs = ice_shelf("dual")
    model = IceShelf(variant="dual") + velocity_bc

    with pytest.raises(ModelError, match="nothing to solve"):
        icepack.Solver(Model([]), outputs | inputs)

    with pytest.raises(ModelError, match="No values supplied"):
        icepack.Solver(model, {"velocity": outputs["velocity"]} | inputs)

    other = firedrake.split(z.copy(deepcopy=True))[2]
    with pytest.raises(ModelError, match="one function"):
        icepack.Solver(model, {**outputs, "membrane_stress": other} | inputs)

    with pytest.raises(ModelError, match="stage type"):
        icepack.Solver(
            MassBalance(),
            outputs | inputs,
            timestep=Constant(1.0),
            problem_parameters={"stage_type": "imex"},
        )


def test_time_arguments():
    r"""Check that mixing up static and time-dependent models is an error, for
    example if you forget the mass balance"""
    z, outputs, inputs = ice_shelf("primal")
    momentum_balance = IceShelf(variant="primal") + velocity_bc
    for kw in (
        {"timestep": Constant(1.0)},
        {"time": Constant(0.0)},
        {"method": irksome.BackwardEuler()},
    ):
        with pytest.raises(ModelError, match="no time derivatives"):
            icepack.Solver(momentum_balance, outputs | inputs, **kw)

    with pytest.raises(ModelError, match="needs a `timestep`"):
        icepack.Solver(MassBalance(), outputs | inputs)


def melting_ice(variant):
    r"""Return a mass balance model and fields where some of the ice melts"""
    mesh = firedrake.UnitSquareMesh(8, 8)
    Q = firedrake.FunctionSpace(mesh, "CG", 1)
    V = firedrake.VectorFunctionSpace(mesh, "CG", 1)
    x = firedrake.SpatialCoordinate(mesh)[0]
    h = firedrake.Function(Q).interpolate(1 - x / 2)
    fields = {
        "thickness": h,
        "velocity": firedrake.Function(V).interpolate(as_vector((1 + x, 0))),
        "sources": Constant(-2.0),
        "thickness_in": Constant(1.0),
        "inflow_ids": (1,),
    }
    return MassBalance(variant=variant), fields


@pytest.mark.parametrize("method", [None, irksome.RadauIIA(2)])
def test_nonnegative_mass_balance(method):
    r"""Check that the thickness stays positive without the user picking any
    solver options, and that it wouldn't have otherwise"""
    for variant in ("unconstrained", "nonnegative"):
        model, fields = melting_ice(variant)
        solver = icepack.Solver(model, fields, timestep=0.1, method=method)
        for step in range(4):
            solver.advance()

        h = fields["thickness"].dat.data_ro
        if variant == "unconstrained":
            assert h.min() < -1e-2
        else:
            assert h.min() > -1e-12
            assert 0 < np.sum(h < 1e-12) < len(h)


def test_coupled_bounds():
    r"""Check that a bound on the thickness of a coupled problem applies to the
    thickness only"""
    z, outputs, inputs = ice_shelf("dual")
    inputs["sources"] = Constant(-20.0)
    mass_balance = MassBalance() + LowerBound("thickness", 390.0)
    model = IceShelf(variant="dual") + velocity_bc + mass_balance
    solver = icepack.Solver(model, outputs | inputs, timestep=1.0)
    for step in range(3):
        solver.advance()

    u, h, M = z.subfunctions
    assert h.dat.data_ro.min() > 390.0 - 1e-8
    assert 0 < np.sum(h.dat.data_ro < 390.0 + 1e-8) < len(h.dat.data_ro)
    assert u.dat.data_ro.max() < 390.0


def test_bounds_errors():
    model, fields = melting_ice("nonnegative")

    def make_solver(**kwargs):
        return icepack.Solver(model, fields, timestep=0.1, **kwargs)

    with pytest.raises(ModelError, match="newtonls"):
        make_solver(solver_parameters={"snes_type": "newtonls"})
    with pytest.raises(NotImplementedError, match="fieldsplit"):
        make_solver(solver_parameters={"pc_type": "fieldsplit"})
    with pytest.raises(ModelError, match="use Euler or Radau-IIA with bounds"):
        make_solver(method=irksome.DiscontinuousGalerkinScheme(1))

    # We can't solve for only the thickness on a mixed space if it has bounds
    z, outputs, inputs = ice_shelf("primal")
    with pytest.raises(NotImplementedError, match="on their own"):
        icepack.Solver(model, outputs | inputs, timestep=1.0)

    with pytest.raises(ValueError, match="variant"):
        MassBalance(variant="nonegative")
