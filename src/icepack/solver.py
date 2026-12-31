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

import irksome
from irksome.ufl.deriv import TimeDerivative
from petsctools import flatten_parameters
from ufl.algorithms.analysis import extract_coefficients, extract_type
import firedrake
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
        # PETSc segfaults if we use a fieldsplit when some of the nodes are at
        # their bounds. TODO: Try again when PETSc has a nonlinear fieldsplit.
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
    outputs: dict,
    inputs: dict,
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

    Parameters
    ----------
    model : Model
    outputs : dict
        The variables to solve for. Any that the model doesn't solve for are
        treated as inputs, so you can use the same dictionary with a model and
        with parts of that model.
    inputs : dict
        All the other variables, including IDs of boundary segments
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
        raise ModelError("Model has no forms, so there is nothing to solve for!")

    fields = {**inputs, **outputs}
    form = model.form(**fields)
    bcs = model.bcs(**fields)
    state, active = _extract_state({key: fields[key] for key in model.outputs})
    names = [V.name for V in state.function_space()]
    is_partial = len(active) < len(names)

    problem_parameters = dict(problem_parameters or {})
    solver_parameters = dict(solver_parameters or {})

    if not _has_time_derivative(form):
        time_args = {"timestep": timestep, "method": method, "time": time}
        if extra := [key for key, value in time_args.items() if value is not None]:
            raise ModelError(
                f"Model has no time derivatives, so it can't use {extra}! Is it "
                f"missing a form, for example the mass balance?"
            )

        if is_partial:
            solver_parameters = _partial_solver_parameters(
                solver_parameters, active, names
            )
        problem = firedrake.NonlinearVariationalProblem(
            form, state, bcs=bcs, **problem_parameters
        )
        return firedrake.NonlinearVariationalSolver(
            problem, solver_parameters=solver_parameters
        )

    if timestep is None:
        raise ModelError("Model has a time derivative, so it needs a `timestep`!")

    method = method or irksome.BackwardEuler()
    if time is None:
        time = firedrake.Constant(0.0)

    if is_partial:
        stage_type = problem_parameters.get("stage_type", "deriv")
        num_copies = _num_stage_copies(method, stage_type)
        active = [len(names) * k + i for k in range(num_copies) for i in active]
        solver_parameters = _partial_solver_parameters(
            solver_parameters, active, names * num_copies
        )

    stepper = irksome.TimeStepper(
        form,
        method,
        time,
        timestep,
        state,
        bcs=bcs,
        solver_parameters=solver_parameters,
        **problem_parameters,
    )
    if is_partial:
        _refresh_stages_on_advance(stepper)
    return stepper
