# Copyright (C) 2026 by Daniel Shapero <shapero@uw.edu>
#
# This file is part of icepack.
#
# icepack is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# The full text of the license can be found in the file LICENSE in the
# icepack source directory or at <http://www.gnu.org/licenses/>.

import functools
import irksome
from irksome.ufl.deriv import TimeDerivative
from petsctools import flatten_parameters
from ufl.algorithms.analysis import extract_coefficients, extract_type
import firedrake
from firedrake import NonlinearVariationalProblem, NonlinearVariationalSolver
import numpy as np
from icepack.models import Model
from icepack.models.model import ModelError


def _has_time_derivative(form):
    return bool(extract_type(form, TimeDerivative))


def _extract_state(outputs):
    r"""Return the function that all the outputs of a model are components of,
    and the index of each output in its function space"""
    states = {z for field in outputs.values() for z in extract_coefficients(field)}
    if len(states) != 1:
        raise ModelError(
            f"Outputs {list(outputs)} need to be components of one function, but "
            f"they use {len(states)}! Create a function on a mixed space and get "
            f"its components with `firedrake.split`."
        )

    state, = states
    # Splitting a vector function that isn't mixed gives its scalar entries
    is_mixed = len(state.function_space()) > 1
    components = firedrake.split(state) if is_mixed else (state,)
    if bad_outputs := [key for key, q in outputs.items() if q not in components]:
        raise ModelError(
            f"Outputs {bad_outputs} need to be either a `Function` or a component "
            f"of a split `Function`!"
        )

    return state, sorted(components.index(field) for field in outputs.values())


def _num_stage_copies(method, stage_type="deriv"):
    r"""Return how many copies of the state a timestepper solves for at once"""
    if stage_type in ("dirk", "explicit"):
        return 1
    if stage_type in ("deriv", "value") and hasattr(method, "num_stages"):
        return method.num_stages
    raise ModelError(
        f"Can't solve for only some fields of a mixed function using {method} "
        f"with stage type `{stage_type}`!"
    )


def _separate_options(parameters):
    r"""Return the options for the nonlinear solver and the matrix, and those for
    the linear solver, including defaults"""
    parameters = flatten_parameters(parameters)
    if "pc_type" in parameters:
        defaults = {"ksp_type": "gmres"}
    else:
        defaults = firedrake.NonlinearVariationalSolver.DEFAULT_KSP_PARAMETERS
    linear = {**defaults, **parameters}

    nonlinear = {
        key: linear.pop(key) for key in list(linear)
        if key.startswith(("snes_", "mat_type", "pmat_type"))
    }
    return nonlinear, linear


def _fieldsplit_parameters(splits, names):
    r"""Return parameters for an additive fieldsplit, given the fields and the
    options for each split and the names of all the function spaces"""
    parameters = {"pc_type": "fieldsplit", "pc_fieldsplit_type": "additive"}
    for index, (fields, options) in enumerate(splits):
        # PETSc uses the name of the field, if it has one, for a split of only
        # one field and numbers the rest
        name = names[fields[0]] if len(fields) == 1 else None
        parameters[f"pc_fieldsplit_{index}_fields"] = ",".join(map(str, fields))
        parameters[f"fieldsplit_{name or index}"] = options
    return parameters


def _partial_solver_parameters(parameters, active, names):
    r"""Return solver parameters that work when solving for only the `active`
    fields of a mixed function"""
    nonlinear, linear = _separate_options(parameters)
    if nonlinear.get("snes_type") == "vinewtonrsls":
        # TODO: PETSc crashes with fieldsplit + bounds, try again later
        raise NotImplementedError(
            "Can't use `vinewtonrsls` to solve for only some fields of a mixed "
            "function! You have to solve for those fields on their own."
        )

    frozen = [index for index in range(len(names)) if index not in active]
    do_nothing = {"ksp_type": "preonly", "pc_type": "none"}
    splits = [(active, linear), (frozen, do_nothing)]
    return {
        **nonlinear, "ksp_type": "preonly", **_fieldsplit_parameters(splits, names)
    }


def _make_bounds(bounds, fields, state):
    r"""Return functions for the upper and lower bounds of the whole state;
    the bounds are +/- infinity for every unbounded state variable"""
    space = state.function_space()
    components = firedrake.split(state) if len(space) > 1 else (state,)
    functions = {
        "lower": firedrake.Function(space).assign(-np.inf),
        "upper": firedrake.Function(space).assign(+np.inf),
    }
    for name, sides in bounds.items():
        index = components.index(fields[name])
        for side, value in sides.items():
            functions[side].subfunctions[index].interpolate(value)
    return functions["lower"], functions["upper"]


def _bounded_solver_parameters(parameters):
    r"""Return solver parameters that work with bounds constraints"""
    parameters = {"snes_type": "vinewtonrsls", **flatten_parameters(parameters)}
    snes_type = parameters["snes_type"]
    if snes_type not in ("vinewtonrsls", "vinewtonssls"):
        raise ModelError(f"Can't use `{snes_type}` for a model that has bounds!")
    if snes_type == "vinewtonssls":
        raise ModelError(
            "vinewtonssls always diverges so I'm going to save you some time "
            "and throw an error right now"
        )

    if snes_type == "vinewtonrsls" and parameters.get("pc_type") == "fieldsplit":
        raise NotImplementedError(
            "Can't use a fieldsplit preconditioner for a model with bounds "
            "constraints due to limitations in PETSc"
        )
    return parameters


def _refresh_stages_on_advance(stepper):
    r"""Patch a timestepper to start every step from the current state

    Some timesteppers solve for the values of the state at each stage, but only
    fill these in once, on creation. Any fields that we don't solve for would go
    back to their old values if they were changed after that, for example by
    another solver.
    """
    if not hasattr(stepper, "set_initial_guess"):
        return

    advance = stepper.advance
    def refresh_and_advance():
        stepper.set_initial_guess()
        return advance()

    stepper.advance = refresh_and_advance


def Solver(
    model: Model,
    fields: dict,
    timestep: float | firedrake.Constant | None = None,
    problem_parameters: dict | None = None,
    solver_parameters: dict | None = None,
    method=None,
    time: firedrake.Constant | None = None,
):
    r"""Return a solver for the outputs of a model given all of its inputs

    If any of the forms in the model has a time derivative, this returns an
    Irksome timestepper, which has a method `advance`. Otherwise, it returns a
    `firedrake.NonlinearVariationalSolver`, which has a method `solve`. Either
    way, the outputs are updated in place.

    The outputs can be a single function or the components of a function on a
    mixed space, which you get from `firedrake.split`. The model doesn't have to
    solve for every component. For example, if a function has both velocity and
    thickness components and the model is only the momentum balance, then the
    solver updates the velocity and leaves the thickness as it is.

    If the model has bounds, this class will pick solver options that work with
    them. The bounds are only evaluated once, when you create the solver.

    Parameters
    ----------
    model : Model
    fields : dict
        All the outputs and inputs of the model by name, including IDs of
        boundary segments
    timestep : float or firedrake.Constant
        Required for a time-dependent model. This, `method`, and `time` are an
        error for a static model.
    problem_parameters : dict
        Passed on to `firedrake.NonlinearVariationalProblem` for a static model
        or `irksome.TimeStepper` for a time-dependent model, for example
        `form_compiler_parameters` or `stage_type`
    solver_parameters : dict
        PETSc options. If the model only solves for some components of a mixed
        function, the options for the linear solver apply to those components
        alone, and any field numbers for a nested fieldsplit count only them.
    method : irksome.ButcherTableau or irksome.GalerkinScheme
        The timestepping scheme, defaults to backward Euler
    time : firedrake.Constant
        The starting time, defaults to 0. If any inputs depend on time, pass the
        same constant that you used to define them and update it after every
        step; Irksome doesn't do this for you.
    """
    if not model.outputs:
        raise ModelError("Model has no forms; there is nothing to solve for!")

    form = model.form(**fields)
    bcs = model.bcs(**fields)
    state, active = _extract_state({key: fields[key] for key in model.outputs})
    names = [V.name for V in state.function_space()]
    is_partial = len(active) < len(names)

    pparams = dict(problem_parameters or {})
    # Firedrake takes full Newton steps by default, with no line search
    sparams = {
        "snes_linesearch_type": "secant",
        **flatten_parameters(solver_parameters or {}),
    }

    bounds = None
    if model.bounds:
        values = model.evaluate_bounds(**fields)
        bounds = _make_bounds(values, fields, state)
        sparams = _bounded_solver_parameters(sparams)

    if not _has_time_derivative(form):
        time_args = {"timestep": timestep, "method": method, "time": time}
        if extra := [key for key, value in time_args.items() if value is not None]:
            raise ModelError(
                f"Model has no time derivatives, so it can't use {extra}! Is it "
                f"missing a form, for example the mass balance?"
            )

        if is_partial:
            sparams = _partial_solver_parameters(sparams, active, names)

        problem = NonlinearVariationalProblem(form, state, bcs=bcs, **pparams)
        solver = NonlinearVariationalSolver(problem, solver_parameters=sparams)
        if bounds:
            solver.solve = functools.partial(solver.solve, bounds=bounds)
        return solver

    if timestep is None:
        raise ModelError("Model has a time derivative, so it needs a `timestep`!")

    method = method or irksome.BackwardEuler()
    if time is None:
        time = firedrake.Constant(0.0)

    if bounds:
        if not isinstance(method, irksome.RadauIIA):
            msg = f"Can only use Euler or Radau-IIA with bounds, not {method}"
            raise ModelError(msg)

        # We need the stage-value form of RK + Bernstein collocation
        rk_params = {"stage_type": "value", "basis_type": "Bernstein"}
        pparams = {**pparams, **rk_params, "bounds": ("stage", *bounds)}

    if is_partial:
        stage_type = pparams.get("stage_type", "deriv")
        num_copies = _num_stage_copies(method, stage_type)
        active = [len(names) * k + i for k in range(num_copies) for i in active]
        sparams = _partial_solver_parameters(sparams, active, names * num_copies)

    kw = {"bcs": bcs, "solver_parameters": sparams, **pparams}
    stepper = irksome.TimeStepper(form, method, time, timestep, state, **kw)
    if is_partial:
        _refresh_stages_on_advance(stepper)
    return stepper
