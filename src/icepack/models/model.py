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

import collections
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
import difflib
import inspect
import numbers
from typing import Any, Self
import numpy as np
import networkx
import firedrake
import ufl


def get_test_function(u):
    r"""Given a single component `u` of a function in a mixed space, return
    the test function `v` corresponding to `u`"""
    z, = ufl.algorithms.extract_coefficients(u)
    Z = z.function_space()
    w = firedrake.TestFunction(Z)
    return firedrake.replace(u, {z: w})


class ModelError(Exception):
    pass


def _keyword_parameters(
    function: Callable,
) -> tuple[tuple[str, ...], dict[str, Any]]:
    r"""Return the names of the parameters of `function` and the default values
    of those that have them"""
    parameters = inspect.signature(function).parameters.values()
    name = function.__name__
    if not all(p.kind == p.KEYWORD_ONLY for p in parameters):
        raise ModelError(f"All parameters of `{name}` must be keyword-only!")

    defaults = {p.name: p.default for p in parameters if p.default is not p.empty}
    # Defaults can only be numbers (physical constants) or () (no boundary IDs)
    if bad_defaults := [
        key for key, val in defaults.items()
        if not (isinstance(val, numbers.Real) or val == ())
    ]:
        msg = f"Defaults {bad_defaults} of `{name}` aren't numbers!"
        raise ModelError(msg)

    return tuple(p.name for p in parameters), defaults


def _repr_markdown(component) -> str:
    r"""Display the name, inputs, outputs, and description in Jupyter"""
    def show(name):
        if name not in component.defaults:
            return f"`{name}`"
        value = component.defaults[name]
        text = f"{value:.3g}" if isinstance(value, float) else repr(value)
        return f"`{name}={text}`"

    inputs = ", ".join(show(name) for name in component.inputs)
    outputs = ", ".join(f"`{name}`" for name in _outputs(component))
    cls = type(component).__name__
    weight = float(getattr(component, "weight", 1.0))
    scale = {1.0: "", -1.0: "-"}.get(weight, f"{weight:.3g} × ")
    header = f"**{cls}** {scale}`{component.name}`: {inputs} → {outputs}"
    return f"{header}\n\n{inspect.cleandoc(component.description)}"


@dataclass(frozen=True)
class Equation:
    r"""An explicit formula for a single derived variable in terms of others"""
    output: str
    inputs: tuple[str, ...]
    function: Callable
    name: str
    description: str = ""
    defaults: dict[str, Any] = field(default_factory=dict, hash=False)

    _repr_markdown_ = _repr_markdown

    def evaluate(self, **kwargs):
        return self.function(**{key: kwargs[key] for key in self.inputs})


@dataclass(frozen=True)
class VariationalForm:
    outputs: tuple[str, ...]
    inputs: tuple[str, ...]
    function: Callable
    name: str
    description: str = ""
    weight: float | firedrake.Constant = 1.0
    defaults: dict[str, Any] = field(default_factory=dict, hash=False)

    _repr_markdown_ = _repr_markdown

    def form(self, **kwargs) -> firedrake.Form:
        kw = {key: kwargs[key] for key in self.inputs + self.outputs}
        return self.weight * self.function(**kw)

    def __rmul__(self, value: float | firedrake.Constant) -> Self:
        if not isinstance(value, (numbers.Real, ufl.core.expr.Expr)):
            msg = f"Expected float or Constant, got {type(value)}"
            raise TypeError(msg)
        if not ufl.checks.is_scalar_constant_expression(value):
            msg = f"Expected scalar constant expression, got {value}"
            raise TypeError(msg)
        return replace(self, weight=value * self.weight)

    def __neg__(self) -> Self:
        return -1.0 * self


def _derivative(J, u):
    # NOTE: Dirty hack to work around bug in UFL fixed in PR #642, remove once
    # that PR is released
    v = get_test_function(u)
    if isinstance(u, ufl.classes.ListTensor):
        v = tuple(v[i] for i in np.ndindex(v.ufl_shape))
        return ufl.derivative(J, u, v)
    return firedrake.derivative(J, u, v)


class MinimizationForm(VariationalForm):
    def objective(self, **kwargs) -> firedrake.Form:
        kw = {key: kwargs[key] for key in self.inputs + self.outputs}
        return self.weight * self.function(**kw)

    def form(self, **kwargs) -> firedrake.Form:
        J = self.objective(**kwargs)
        us = [kwargs[key] for key in self.outputs]
        dJ = sum(_derivative(J, u) for u in us)
        return ufl.algorithms.expand_derivatives(dJ)


def _form(*, outputs, name, description, cls):
    if isinstance(outputs, (str, bytes)):
        outputs = [outputs]
    outputs = tuple(outputs)

    def decorator(function):
        parameters, defaults = _keyword_parameters(function)
        fn_name = function.__name__
        if missing := [key for key in outputs if key not in parameters]:
            msg = f"Form `{fn_name}` doesn't take outputs {missing}!"
            raise ModelError(msg)
        if defaulted := [key for key in outputs if key in defaults]:
            msg = f"Form `{fn_name}` has default values for outputs {defaulted}!"
            raise ModelError(msg)
        return cls(
            outputs=outputs,
            inputs=tuple(p for p in parameters if p not in outputs),
            function=function,
            name=name or fn_name,
            description=description,
            defaults=defaults,
        )

    return decorator


def variational_form(*, outputs, name="", description=""):
    r"""Produce a `VariationalForm` from an ordinary Python function by naming
    the outputs"""
    return _form(
        outputs=outputs, name=name, description=description, cls=VariationalForm
    )


def minimization_form(*, outputs, name="", description=""):
    r"""Produce a `MinimizationForm` from an ordinary Python function by naming
    the outputs"""
    return _form(
        outputs=outputs, name=name, description=description, cls=MinimizationForm
    )


def equation(output, name="", description=""):
    r"""Produce an `Equation` from an ordinary Python function by naming the
    output"""
    def decorator(function):
        inputs, defaults = _keyword_parameters(function)
        if output in inputs:
            msg = f"Equation `{function.__name__}` takes its own output as input!"
            raise ModelError(msg)
        return Equation(
            output=output,
            inputs=inputs,
            function=function,
            name=name or function.__name__,
            description=description,
            defaults=defaults,
        )

    return decorator


@dataclass(frozen=True)
class BoundaryCondition:
    r"""A Dirichlet boundary condition for a single state variable

    The IDs of the boundary segments where the condition applies are an input
    like any other, the name of which is stored in `boundary`."""
    output: str
    boundary: str
    inputs: tuple[str, ...]
    function: Callable
    name: str
    description: str = ""
    defaults: dict[str, Any] = field(default_factory=dict, hash=False)

    _repr_markdown_ = _repr_markdown

    def bc(self, **kwargs) -> firedrake.DirichletBC:
        kw = {key: kwargs[key] for key in self.inputs if key != self.boundary}
        expr = self.function(**kw)
        q = kwargs[self.output]

        if isinstance(q, firedrake.Function):
            fn_space = q.function_space()
        elif isinstance(q, (ufl.indexed.Indexed, ufl.tensors.ListTensor)):
            z, = ufl.algorithms.analysis.extract_coefficients(q)
            Z = z.function_space()
            index = firedrake.split(z).index(q)
            fn_space = Z.sub(index)
        else:
            raise ModelError(
                f"Expected a `Function` or a component of a split `Function`, "
                f"received a {type(q)}"
            )

        indices = list(kwargs[self.boundary])
        return firedrake.DirichletBC(fn_space, expr, indices)


def boundary_condition(*, output, boundary, name="", description=""):
    r"""Produce a `BoundaryCondition` from an ordinary Python function by
    naming the output and the IDs of the boundary segments"""
    def decorator(function):
        inputs, defaults = _keyword_parameters(function)
        if output in inputs:
            msg = f"BC `{function.__name__}` takes its own output as input!"
            raise ModelError(msg)
        if boundary in (*inputs, output):
            msg = (
                f"BC `{function.__name__}` uses `{boundary}` for both the "
                f"boundary IDs and another variable!"
            )
            raise ModelError(msg)
        return BoundaryCondition(
            output=output,
            boundary=boundary,
            inputs=(*inputs, boundary),
            function=function,
            name=name or function.__name__,
            description=description,
            defaults=defaults,
        )

    return decorator


@dataclass(frozen=True)
class Bound:
    r"""A constraint that a state variable stays within upper/lower bounds, for
    example that ice thickness is always >= 0

    Bounds constraints are limited to simple time-invariant constraints. For
    example, we can say that the ice base $z_b$ is always greater than the bed
    elevation $b$ if the bed elevation is an external input that does not vary
    in time. If on the other hand $b$ is also a state variable, then we cannot
    form an inequality constraint between two state variables. This limitation
    might be lifted in future with support for mixed complementarity problems
    in PETSc and Firedrake.
    """
    output: str
    value: float | str

    def __post_init__(self):
        if not isinstance(self.value, (numbers.Real, str)):
            msg = f"Expected a number or variable name, got {type(self.value)}"
            raise TypeError(msg)

    @property
    def name(self) -> str:
        # Variables can't have spaces in their names, so this never clashes
        return f"{self.output} {self.side} bound"

    @property
    def inputs(self) -> tuple[str, ...]:
        return (self.value,) if isinstance(self.value, str) else ()

    def evaluate(self, **kwargs):
        return kwargs[self.value] if isinstance(self.value, str) else self.value

    def _repr_markdown_(self) -> str:
        symbol = {"lower": "≥", "upper": "≤"}[self.side]
        return f"**{type(self).__name__}** `{self.output}` {symbol} `{self.value}`"


class LowerBound(Bound):
    side = "lower"


class UpperBound(Bound):
    side = "upper"


Component = VariationalForm | Equation | BoundaryCondition | Bound


def _outputs(component: Component) -> tuple[str, ...]:
    if isinstance(component, (Equation, BoundaryCondition, Bound)):
        return (component.output,)
    return component.outputs


def _kind(component: Component) -> str:
    if isinstance(component, Equation):
        return "equation"
    if isinstance(component, BoundaryCondition):
        return "boundary_condition"
    if isinstance(component, Bound):
        return "bound"
    if isinstance(component, VariationalForm):
        return "form"
    raise ModelError(f"Unknown kind for `{type(component)}`!")


def rename(component: Component, name: str, /, **variables: str):
    r"""Return a copy of a form, equation, or boundary condition with a new
    name and with some of its variables renamed."""
    names = {key: key for key in component.inputs + _outputs(component)}
    if unknown := [key for key in variables if key not in names]:
        raise ModelError(f"`{component.name}` has no variables {unknown}!")

    names.update(variables)
    old_names = {new: old for old, new in names.items()}
    if len(old_names) < len(names):
        raise ModelError(f"Renaming merges two variables of `{component.name}`!")

    def function(**kwargs):
        return component.function(
            **{old_names[key]: value for key, value in kwargs.items()}
        )

    if isinstance(component, VariationalForm):
        outputs = {"outputs": tuple(names[key] for key in component.outputs)}
    else:
        outputs = {"output": names[component.output]}
    if isinstance(component, BoundaryCondition):
        outputs["boundary"] = names[component.boundary]

    return replace(
        component,
        name=name,
        inputs=tuple(names[key] for key in component.inputs),
        function=function,
        defaults={names[key]: val for key, val in component.defaults.items()},
        **outputs,
    )


def build_model_graph(
    forms: Iterable[VariationalForm],
    equations: Iterable[Equation],
    boundary_conditions: Iterable[BoundaryCondition] = (),
    bounds: Iterable[Bound] = (),
) -> networkx.DiGraph:
    r"""Return a directed graph describing the relationships between variables,
    forms, equations, boundary conditions, and bounds

    Every node has a `kind` attribute. The components are one of "form",
    "equation", "boundary_condition", or "bound". The variables are "state" if
    a form solves for them, "derived" if an equation computes them, or "input"
    otherwise. Edges go from each input variable to a component and from a
    component to its outputs."""
    components = [*forms, *equations, *boundary_conditions, *bounds]

    fn_names = collections.Counter(component.name for component in components)
    if duplicates := [name for name, count in fn_names.items() if count > 1]:
        msg = f"Form / equation / BC / bound names must be unique: {duplicates}"
        raise ModelError(msg)

    variables = list(dict.fromkeys(
        variable
        for component in components
        for variable in (*component.inputs, *_outputs(component))
    ))
    if clashes := [name for name in variables if name in fn_names]:
        msg = f"Names used for both a variable and a form/equation/BC/bound: {clashes}"
        raise ModelError(msg)

    graph = networkx.DiGraph()
    for component in components:
        graph.add_node(component.name, kind=_kind(component), component=component)
        graph.add_edges_from((var, component.name) for var in component.inputs)
        graph.add_edges_from((component.name, var) for var in _outputs(component))

    for variable in variables:
        kinds = {graph.nodes[p]["kind"] for p in graph.predecessors(variable)}
        graph.nodes[variable]["kind"] = (
            "state" if "form" in kinds else
            "derived" if "equation" in kinds else
            "input"
        )

    return graph


def _validate(graph: networkx.DiGraph):
    for variable, kind in graph.nodes(data="kind"):
        if kind not in ("state", "derived"):
            continue

        # All of the forms or equations that produce this variable as output
        producers = collections.defaultdict(list)
        for p in graph.predecessors(variable):
            producers[graph.nodes[p]["kind"]].append(p)

        if producers["form"] and producers["equation"]:
            msg = (
                f"State variable `{variable}` is solved for by forms "
                f"{producers['form']} but also computed by equations "
                f"{producers['equation']}!"
            )
            raise ModelError(msg)

        if len(producers["equation"]) > 1:
            msg = (
                f"Variable `{variable}` is computed by more than one "
                f"equation: {producers['equation']}!"
            )
            raise ModelError(msg)

    # Boundary conditions and bounds only make sense for variables that we solve for
    kinds = dict(graph.nodes(data="kind"))
    for node, component in graph.nodes(data="component"):
        if kinds[node] not in ("boundary_condition", "bound"):
            continue

        label = kinds[node].replace("_", " ").capitalize()
        if kinds[component.output] != "state":
            msg = (
                f"{label} `{node}` constrains `{component.output}`, which no form "
                f"solves for!"
            )
            raise ModelError(msg)

        # We evaluate the bounds before solving for anything
        states = [v for v in networkx.ancestors(graph, node) if kinds[v] == "state"]
        if kinds[node] == "bound" and states:
            msg = f"{label} `{node}` depends on {states}, which the model solves for!"
            raise ModelError(msg)


def _get_defaults(components: list[Component]) -> dict[str, Any]:
    r"""Return the default values of inputs that have them"""
    # Outputs never have defaults, so this includes state and derived variables
    required = {
        name
        for component in components
        for name in (*component.inputs, *_outputs(component))
        if name not in component.defaults
    }

    defaults = {}
    for component in components:
        for name, value in component.defaults.items():
            if name not in required and defaults.setdefault(name, value) != value:
                raise ModelError(f"Inconsistent default values for `{name}`!")

    return defaults


def _evaluation_schedule(graph: networkx.DiGraph) -> list[Equation]:
    r"""Return the equations in an order where each one only depends on the
    inputs, the state variables, and the outputs of earlier equations"""
    eqn_graph = graph.subgraph(
        node for node, kind in graph.nodes(data="kind")
        if kind not in ("form", "boundary_condition", "bound")
    )
    try:
        cycle = networkx.find_cycle(eqn_graph)
    except networkx.NetworkXNoCycle:
        cycle = []
    if cycle:
        path = " -> ".join([source for source, _ in cycle] + [cycle[0][0]])
        raise ModelError(f"Equations need to be acyclic, found cycle {path}")

    return [
        eqn_graph.nodes[node]["component"]
        for node in networkx.topological_sort(eqn_graph)
        if eqn_graph.nodes[node]["kind"] == "equation"
    ]


def _close_matches(expected, given):
    return [
        f"`{matches[0]}` -> `{name}`"
        for name in expected
        if (matches := difflib.get_close_matches(name, given, n=1))
    ]


class Model:
    r"""Generic class describing arbitrary physics models; consists of a
    collection of variational forms, equations for derived variables, boundary
    conditions, and bounds"""
    def __init__(
        self,
        forms: list[VariationalForm],
        equations: list[Equation] = (),
        boundary_conditions: list[BoundaryCondition] = (),
        bounds: list[Bound] = (),
    ):
        self.graph = build_model_graph(
            forms, equations, boundary_conditions, bounds
        )
        _validate(self.graph)
        self.forms = list(forms)
        self.equations = _evaluation_schedule(self.graph)
        self.boundary_conditions = list(boundary_conditions)
        self.bounds = list(bounds)
        self.defaults = _get_defaults(
            self.forms + self.equations + self.boundary_conditions
        )

    def _variables(self, kind: str) -> list[str]:
        return [var for var, k in self.graph.nodes(data="kind") if k == kind]

    @property
    def outputs(self) -> list[str]:
        r"""The state variables that the model solves for"""
        return self._variables("state")

    @property
    def inputs(self) -> list[str]:
        r"""The variables that the user supplies; the ones in `defaults` are
        optional"""
        return self._variables("input")

    @property
    def derived(self) -> list[str]:
        r"""The variables that are computed by equations"""
        return self._variables("derived")

    def _check_arguments(self, kwargs):
        known = {*self.inputs, *self.outputs, *self.derived}
        unknown = [key for key in kwargs if key not in known]
        missing = [
            key for key in self.inputs + self.outputs
            if not (key in kwargs or key in self.defaults)
        ]

        if missing:
            matches = _close_matches(missing, unknown)
            hint = f" Possible misspellings: {', '.join(matches)}" if matches else ""
            raise ModelError(f"No values supplied for {missing}!" + hint)

        # A misspelled optional argument isn't missing, so it would silently
        # fall back to its default value
        unset = [key for key in self.defaults if key not in kwargs]
        if typos := _close_matches(unset, unknown):
            msg = f"Possible misspellings of optional arguments: {', '.join(typos)}"
            raise ModelError(msg)

    def _evaluate(self, kwargs) -> dict[str, Any]:
        r"""Return the values of all variables, including defaults and the
        derived variables"""
        self._check_arguments(kwargs)

        values = {**self.defaults, **kwargs}
        for eqn in self.equations:
            values[eqn.output] = eqn.evaluate(**values)
        return values

    def form(self, **kwargs) -> firedrake.Form:
        r"""Return the sum of all the forms in the model"""
        values = self._evaluate(kwargs)
        return sum(form.form(**values) for form in self.forms)

    def bcs(self, **kwargs) -> list[firedrake.DirichletBC]:
        r"""Return the Dirichlet boundary conditions, leaving out any that have
        no boundary IDs"""
        values = self._evaluate(kwargs)
        return [
            bc.bc(**values) for bc in self.boundary_conditions
            if len(values[bc.boundary]) > 0
        ]

    def evaluate_bounds(self, **kwargs) -> dict[str, dict[str, Any]]:
        r"""Return the bounds on each variable that has any, for example
        `{"thickness": {"lower": 0.0}}`"""
        values = self._evaluate(kwargs)
        bounds = collections.defaultdict(dict)
        for bound in self.bounds:
            bounds[bound.output][bound.side] = bound.evaluate(**values)
        return dict(bounds)

    def __add__(self, arg: Component | Iterable[Component] | Self) -> Self:
        r"""Return a new model with additional forms, equations, boundary
        conditions, or bounds"""
        if isinstance(arg, Model):
            components = {
                "form": arg.forms,
                "equation": arg.equations,
                "boundary_condition": arg.boundary_conditions,
                "bound": arg.bounds,
            }
        elif isinstance(arg, Component):
            components = {_kind(arg): [arg]}
        else:
            components = collections.defaultdict(list)
            for c in arg:
                components[_kind(c)].append(c)

        forms = self.forms + components.get("form", [])
        eqns = self.equations + components.get("equation", [])
        bcs = self.boundary_conditions + components.get("boundary_condition", [])
        bounds = self.bounds + components.get("bound", [])
        return Model(
            forms=forms, equations=eqns, boundary_conditions=bcs, bounds=bounds
        )
