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
from firedrake import inner, sym, grad, div, tr, dx, ds
from .model import minimization_form
from . import legacy


_ssa_description = r"""
The shallow shelf approximation (SSA) is a momentum balance model for glaciers
that applies when the ice is thin and floating in hydrostatic equilibrium on a
body of water. The $xx$, $xy$, and $yy$ components of the strain rate tensor
are much larger than the others. In hydrostatic equilibrium, the surface
elevation $s$ is
$$s = -\rho_I / \rho_W \cdot h$$
where $h$ is the ice thickness. The SSA velocity is the solution of a nonlinear
system of partial differential equations. We can also describe this PDE as an
optimization problem.
The quantity to be minimized is
$$J(u) = \int_\Omega\left(\frac{2n}{n + 1}hA^{-1/n}|\dot\varepsilon(u)|_{\mathscr C}^{\frac{1}{n} + 1} - \varrho gh^2\nabla\cdot u\right)\mathrm dx$$
"""


@minimization_form(outputs="velocity", description=_ssa_description)
def shallow_shelf_power(
    *,
    velocity,
    thickness,
    fluidity,
    ice_density,
    water_density,
    gravity,
    flow_law_exponent,
):
    u, h, A = velocity, thickness, fluidity
    ρ_I, ρ_W, g, n = ice_density, water_density, gravity, flow_law_exponent
    ρ = ρ_I * (1 - ρ_I / ρ_W)

    ε = sym(grad(u))
    ε_II = (inner(ε, ε) + tr(ε)**2) / 2
    B = A ** (-1 / n)
    # TODO: regularization
    G_viscosity = 2 * n / (n + 1) * h * B * ε_II ** ((1 + n) / (2 * n))
    G_gravity = 0.5 * ρ * g * h**2 * div(u)

    return (G_viscosity - G_gravity) * dx


def IceShelf(*args, **kwargs):
    return legacy.ice_shelf.IceShelf(*args, **kwargs)
