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

import firedrake
from firedrake import max_value, min_value, inner, grad, dx, ds, dS, jump
import ufl
from irksome import Dt
from .model import variational_form, get_test_function, rename, LowerBound, Model


_transport_description = r"""
A transport equation for a scalar field $\phi$, which represents the density of
some extensive quantity like mass of some chemical species or thermal energy.

The variational form of this problem is
$$\begin{align}
0 & = \int_\Omega\left(\frac{\partial\phi}{\partial t}\psi - \phi u\cdot\nabla\psi - q\psi\right)\mathrm dx
& \qquad + \int_{\partial\Omega}\phi(u\cdot\nu)_+\psi\mathrm d\gamma + \int_{\partial\Omega}\phi_{\text{in}}(u\cdot\nu_)-\psi\mathrm d\gamma)
\end{align}$$
where $u$ is the velocity and $q$ are the sources. The integral on the first
line describes transport of $\phi$ within the domain and the integrals on the
second line describe transport of $\phi$ in and out of the domain boundary.

In the event that we use a discontinuous Galerkin basis to represent $\phi$,
we have to add some extra facet integrals:
$$\ldots + \sum_\gamma\int_\gamma[f][\psi]\mathrm d\gamma.$$
where $f$ is the numerical flux. This form assumes the upwind flux, i.e.
$$f = \phi(u\cdot\nu)_+.$$

This variational form is reused in several places, so the inputs and outputs
have abstract names like `sources` and `field`. It's likely that by the time
you see it these have been renamed to, say, `accumulation` and `thickness`.
"""


@variational_form(outputs="field", description=_transport_description)
def transport_form(*, field, velocity, sources, field_in=0, inflow_ids=()):
    φ, u, q, φ_in = field, velocity, sources, field_in
    ψ = get_test_function(φ)

    F_cells = (Dt(φ) * ψ - φ * inner(u, grad(ψ)) - q * ψ) * dx

    # TODO: find out a way to make this optional if φ is continuous
    mesh = ufl.domain.extract_unique_domain(φ)
    ν = firedrake.FacetNormal(mesh)
    u_ν = max_value(0, inner(u, ν))
    F_facets = jump(φ * u_ν) * jump(ψ) * dS

    F_inflow = φ_in * min_value(0, inner(u, ν)) * ψ * ds(inflow_ids)
    F_outflow = φ * u_ν * ψ * ds

    return F_cells + F_facets + F_inflow + F_outflow


def MassBalance(**kwargs):
    r"""Return a model for the evolution of the ice thickness

    The `variant` is either `unconstrained`, which is the default, or
    `nonnegative`, which keeps the thickness from going below zero. You need the
    latter if the ice can melt away completely, but it takes a more expensive
    solver."""
    variant = kwargs.get("variant", "unconstrained")
    if variant not in ("unconstrained", "nonnegative"):
        raise ValueError("`variant` must be either `unconstrained` or `nonnegative`!")

    # TODO: multiple variants for e.g. a CG or DG thickness, an H(div) or
    # a fully DG velocity, etc.
    # TODO: rename `sources`?
    names = {"field": "thickness", "field_in": "thickness_in"}
    mass_balance = rename(transport_form, "mass_balance", **names)
    bounds = [LowerBound("thickness", 0.0)] if variant == "nonnegative" else []
    return Model([mass_balance], bounds=bounds)
