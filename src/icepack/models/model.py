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
from collections.abc import Callable
from dataclasses import dataclass
import inspect
from itertools import chain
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


@dataclass
class Equation:
    output: str
    inputs: list[str]
    function: Callable
    name: str
    description: str


@dataclass
class VariationalForm:
    outputs: list[str]
    inputs: list[str]
    function: Callable
    name: str
    description: str

    def form(self, **kwargs):
        kw = {key: kwargs[key] for key in self.inputs + self.outputs}
        return self.function(**kw)


@dataclass
class MinimizationForm:
    outputs: list[str]
    inputs: list[str]
    function: Callable
    name: str
    description: str

    def objective(self, **kwargs):
        kw = {key: kwargs[key] for key in self.inputs + self.outputs}
        return self.function(**kw)

    def form(self, **kwargs):
        J = self.objective(**kwargs)
        kw = [(u := kwargs[key], get_test_function(u)) for key in self.outputs]
        dJ = sum(firedrake.derivative(J, u, v) for u, v in kw)
        return ufl.algorithms.expand_derivatives(dJ)


def _form(*, outputs, name="", description="", cls=None):
    if isinstance(outputs, (str, bytes)):
        outputs = [outputs]

    def decorator(function):
        parameters = inspect.signature(function).parameters
        if not all([p.kind == p.KEYWORD_ONLY for p in parameters.values()]):
            raise ModelError("All parameters must be keyword-only!")
        kwarg_names = [param.name for param in parameters.values()]
        inputs = list(set(kwarg_names) - set(outputs))
        return cls(
            outputs=outputs,
            inputs=inputs,
            function=function,
            name=name or function.__name__,
            description=description,
        )

    return decorator


def variational_form(*args, **kwargs):
    r"""Produce a `VariationalForm` from an ordinary Python function by naming
    the outputs"""
    return _form(*args, **kwargs, cls=VariationalForm)


def minimization_form(*args, **kwargs):
    r"""Produce a `MinimizationForm` from an ordinary Python function by naming
    the outputs"""
    return _form(*args, **kwargs, cls=MinimizationForm)


def equation(output, name="", description=""):
    def decorator(function):
        parameters = inspect.signature(function).parameters
        if not all([p.kind == p.KEYWORD_ONLY for p in parameters.values()]):
            raise ModelError("All parameters must be keyword-only!")
        inputs = [param.name for param in parameters.values()]
        return Equation(
            output=output,
            inputs=inputs,
            function=function,
            name=name or function.__name__,
            description=description,
        )

    return decorator


def build_model_graph(forms, equations) -> networkx.DiGraph:
    r"""Return a networkx directed graph describing the relationships between
    variables, output variables, variational forms, and equations"""
    form_names = [form.name for form in forms]
    eqn_names = [eqn.name for eqn in equations]

    counts = collections.Counter(chain(form_names, eqn_names))
    name, count = counts.most_common()[0]
    if count > 1:
        msg = f"form / eqn names must be unique, {name} appears {count} times!"
        raise ModelError(msg)

    # TODO: Check that no form or equation input/output names overlap with
    # form/equation names

    graph = networkx.DiGraph()

    eqn_inputs = [eqn.inputs for eqn in equations]
    graph.add_nodes_from(chain(*eqn_inputs), kind="variable")
    eqn_outputs = [eqn.output for eqn in equations]
    graph.add_nodes_from(eqn_outputs, kind="variable")
    form_inputs = [form.inputs for form in forms]
    graph.add_nodes_from(chain(*form_inputs), kind="variable")
    form_outputs = [form.outputs for form in forms]
    graph.add_nodes_from(chain(*form_outputs), kind="state variable")

    graph.add_nodes_from(form_names, kind="forms")
    graph.add_nodes_from(eqn_names, kind="equations")

    for form in forms:
        name = form.name
        graph.add_edges_from([(name, variable) for variable in form.outputs])
        graph.add_edges_from([(variable, name) for variable in form.inputs])

    for eqn in equations:
        name = eqn.name
        graph.add_edge(name, eqn.output)
        graph.add_edges_from([(variable, name) for variable in eqn.inputs])

    return graph


class Model:
    r"""Generic class describing arbitrary physics models; consists of a
    collection of forms"""
    def __init__(self, forms: list[VariationalForm], equations: list[Equation] = []):
        graph = build_model_graph(forms=forms, equations=equations)

        # Check that no equation eliminates a state variable
        outputs = list(set(chain(*[form.outputs for form in forms])))
        eqn_output_pairs = [
            (eqn, var) for var in outputs
            for eqn in graph.predecessors(var)
            if graph.nodes[eqn]["kind"] == "equations"
        ]
        if eqn_output_pairs:
            eqn, var = eqn_output_pairs[0]
            raise ModelError(f"Equation {eqn} eliminates state variable {var}!")

        # Extract the subgraph of just variables and equations and validate it
        nodes = [node for node, kind in graph.nodes(data="kind") if kind != "forms"]
        eqn_subgraph = graph.subgraph(nodes)
        if not networkx.is_directed_acyclic_graph(eqn_subgraph):
            # TODO: a more detailed error message that finds the cycle
            raise ModelError("Equations need to be acyclic!")

        in_degrees = [eqn_subgraph.in_degree(eqn.output) for eqn in equations]
        if (max_degree := max(in_degrees, default=0)) > 1:
            index = in_degrees.index(max_degree)
            # TODO: say which equations
            name = equations[index].output
            raise ModelError(f"More than one equation eliminates {name}!")

        # Topologically sort the equation subgraph, then take only nodes of
        # kind "equation". This is the evaluation schedule.
        sorted_nodes = networkx.topological_sort(eqn_subgraph)
        schedule = [
            eqn for eqn in sorted_nodes
            if eqn_subgraph.nodes[eqn]["kind"] == "equations"
        ]

        self.forms = forms
        self.equations = [
            [eqn for eqn in equations if eqn.name == name][0]
            for name in schedule
        ]
        self.graph = graph

    @property
    def outputs(self):
        return list(set(chain(*[form.outputs for form in self.forms])))

    @property
    def inputs(self):
        return [
            var for var, kind in self.graph.nodes(data="kind")
            if kind == "variable" and self.graph.in_degree(var) == 0
        ]

    def form(self, **kwargs) -> firedrake.Form:
        for eqn in self.equations:
            kw = {key: kwargs[key] for key in eqn.inputs}
            kwargs[eqn.output] = eqn.function(**kw)
        return sum(form.form(**kwargs) for form in self.forms)
