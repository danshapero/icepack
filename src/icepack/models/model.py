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

from collections.abc import Callable
from dataclasses import dataclass
import inspect
import itertools
import graphviz
import firedrake
import ufl


def get_test_function(u):
    r"""Given a single component `u` of a function in a mixed space, return
    the test function `v` corresponding to `u`"""
    z, = ufl.algorithms.extract_coefficients(u)
    Z = z.function_space()
    w = firedrake.TestFunction(Z)
    return firedrake.replace(u, {z: w})


@dataclass
class Equation:
    output: str
    inputs: list[str]
    function: Callable
    name: str
    description: str


@dataclass
class VariationalForm:
    outputs: str | list[str]
    inputs: list[str]
    function: Callable
    name: str
    description: str

    def form(self, **kwargs):
        kw = {key: kwargs[key] for key in self.inputs + self.outputs}
        return self.function(**kw)


@dataclass
class MinimizationForm:
    outputs: str | list[str]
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
        msg = "All parameters must be keyword-only!"
        assert all([p.kind == p.KEYWORD_ONLY for p in parameters.values()]), msg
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
    r"""Product a `MinimizationForm` from an ordinary Python function by naming
    the outputs"""
    return _form(*args, **kwargs, cls=MinimizationForm)


@dataclass
class Model:
    r"""Generic class describing arbitrary physics models; consists of a
    collection of forms"""
    forms: list[MinimizationForm | VariationalForm]
    # TODO: equations

    @property
    def outputs(self):
        all_outputs = [form.outputs for form in self.forms]
        # TODO: every equation eliminates an output
        return list(set(itertools.chain(*all_outputs)))

    @property
    def inputs(self):
        # TODO: equations create inputs
        all_inputs = [form.inputs for form in self.forms]
        unique_inputs = set(itertools.chain(*all_inputs))
        return list(unique_inputs - set(self.outputs))

    def show_graph(self):
        graph = graphviz.Digraph()
        for name in self.inputs:
            graph.node(name, shape="none")
        for name in self.outputs:
            graph.node(name, shape="ellipse")
        for form in self.forms:
            graph.node(form.name, shape="box")
            for name in form.inputs:
                graph.edge(name, form.name)
            for name in form.outputs:
                graph.edge(form.name, name)

        return graph

    def form(self, **kwargs) -> firedrake.Form:
        return sum(form.form(**kwargs) for form in self.forms)
