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
import ufl
from .model import minimization_form, Model
from . import legacy
from icepack import constants


_viscous_power_preamble = r"""
The shallow shelf approximation (SSA) is a momentum balance model for glaciers
that applies when the ice is thin and when the $xx$, $xy$, and $yy$ components
of the strain rate tensor are much larger than the others.

"""


_viscous_power_description = _viscous_power_preamble + r"""
The SSA velocity is the minimizer of a power dissipation functional. The
viscous part of that functional is
$$J(u) = \frac{2n}{n + 1}\int_\Omega hA^{-1/n}|\dot\varepsilon(u)|_{\mathscr C}^{\frac{1}{n} + 1}\mathrm dx$$
where
$$\dot\varepsilon(u) = \frac{1}{2}\left(\nabla u + \nabla u^\top\right)$$
is the strain rate tensor and $\mathscr C$ is a dimensionless rank-4 tensor
that acts on the strain rate like so:
$$\mathscr C\dot\varepsilon = \frac{\dot\varepsilon + \text{tr}(\dot\varepsilon)I}{2}.$$
"""


@minimization_form(outputs="velocity", description=_viscous_power_description)
def viscous_power(
    *, velocity, thickness, fluidity, flow_law_exponent=constants.glen_flow_law,
):
    u, h, A, n = velocity, thickness, fluidity, flow_law_exponent
    ε = sym(grad(u))
    ε_II = (inner(ε, ε) + tr(ε)**2) / 2
    B = A ** (-1 / n)
    return 2 * n / (n + 1) * h * B * ε_II ** ((1 + n) / (2 * n)) * dx


_dual_viscous_power_description = _viscous_power_preamble + r"""
The membrane stress and velocity are the critical point of a power dissipation
functional. The viscous part of that functional is
$$L(M, u) = \int_\Omega\left(\frac{2}{n + 1}hA|M|_{\mathscr A}^{n + 1} - hM:\dot\varepsilon\right)\mathrm dx$$
where
$$\dot\varepsilon(u) = \frac{1}{2}\left(\nabla u + \nabla u^\top\right)$$
is the strain rate tensor and $\mathscr A$ is a dimensionless rank-4 tensor
that acts on the membrane stress like so:
$$\mathscr AM = \frac{M - \frac{1}{d + 1}\text{tr}(M)I}{2}$$
and $d$ is the spatial dimension of the domain.
"""


@minimization_form(
    outputs=["membrane_stress", "velocity"],
    description=_dual_viscous_power_description,
)
def viscous_power_dual(
    *,
    membrane_stress,
    velocity,
    thickness,
    fluidity,
    flow_law_exponent=constants.glen_flow_law,
):
    M, u, h = membrane_stress, velocity, thickness
    A, n = fluidity, flow_law_exponent

    mesh = ufl.domain.extract_unique_domain(u)
    d = mesh.geometric_dimension
    M_II = (inner(M, M) - tr(M)**2 / (d + 1)) / 2

    ε = sym(grad(u))
    return (2 * h * A / (n + 1) * M_II ** ((n + 1) / 2) - h * inner(M, ε)) * dx


_gravity_power_floating_description = r"""
The shallow shelf approximation (SSA) is a momentum balance model for glaciers
that applies when the ice is thin and the membrane parts of the strain rate
tensor are larger than the others. When the ice is floating and in hydrostatic
equilibrium, there is no basal drag and the surface elevation $s$ is
$$s = (1 - \rho_I / \rho_W) \cdot h$$
where $h$ is the ice thickness. The gravitational part of the power dissipation
functional simplifies compared to the expression for grounded ice:
$$J(u) = -\frac{1}{2}\int_\Omega\varrho gh^2\nabla\cdot u\;\mathrm dx$$
where
$$\varrho = \rho_I\left(1 - \rho_I/\rho_W\right)$$
is the reduced density of ice over water.
"""


@minimization_form(
    outputs="velocity", description=_gravity_power_floating_description
)
def gravity_power_floating(
    *,
    velocity,
    thickness,
    ice_density=constants.ice_density,
    water_density=constants.water_density,
    gravity=constants.gravity,
):
    u, h = velocity, thickness
    ρ_I, ρ_W, g = ice_density, water_density, gravity
    ρ = ρ_I * (1 - ρ_I / ρ_W)
    return -0.5 * ρ * g * h**2 * div(u) * dx


_gravity_power_description = r"""
The shallow shelf approximation (SSA) is a momentum balance model for glaciers
that applies when the ice is thin and the membrane parts of the strain rate
tensor are larger than the others. The gravitational part of the power
dissipation functional is
$$J(u) = -\int_\Omega\rho_Igh\nabla s\cdot u\;\mathrm dx$$
"""


@minimization_form(outputs="velocity", description=_gravity_power_description)
def gravity_power(
    *,
    velocity,
    thickness,
    surface,
    ice_density=constants.ice_density,
    gravity=constants.gravity,
):
    u, h, s = velocity, thickness, surface
    ρ_I, g = ice_density, gravity
    F_cells = ρ_I * g * h * inner(grad(s), u) * dx
    F_facets = ρ_I * g * avg(h) * inner(jump(s), avg(u)) * dS
    return F_cells + F_facets


_friction_law_description = r"""
The default friction law for glaciers is that basal resistance is proportional
to some power of the velocity. This law can be expressed through minimization
of a power dissipation functional. The frictional part of that functional is
$$J(u) = \frac{m}{m + 1}\int_\Omega C|u|^{\frac{1}{m} + 1}\mathrm dx$$
where $C$ is the friction coefficient and $m$ the friction exponent.
"""


@minimization_form(outputs="velocity", description=_friction_law_description)
def friction_power(
    *,
    velocity,
    friction_coefficient,
    friction_exponent=constants.weertman_sliding_law,
):
    u = velocity
    C, m = friction_coefficient, friction_exponent
    return m / (m + 1) * C * inner(u, u) ** ((1 + m) / (2 * m)) * dx


_dual_friction_law_description = r"""
The default friction law for glacies is that basal resistance is proportional
to some power of the velocity. This law can be expressed through minimization
of a power dissipation functional. When we solve for both the velocity and the
basal drag simultaneously, the frictional power dissipation is
$$L(u, \tau) = \int_\Omega\left(\frac{K}{m + 1}|\tau|^{m + 1} - \tau\cdot u\right)\mathrm dx$$
where $K$ is the sliding coefficient and $m$ the friction exponent.

If you are used to the primal form of the momentum balance equation, you'll be
accustomed to working with the friction coefficient $C$ which has units of
stress $\times$ velocity${}^{-1/m}$. When we use the dual form, we instead work
with the sliding coefficient $K$ which has units of velocity $\times$
stress${}^{-m}$.
"""


@minimization_form(
    outputs=["velocity", "basal_stress"],
    description=_dual_friction_law_description,
)
def friction_power_dual(
    *,
    velocity,
    basal_stress,
    sliding_coefficient,
    sliding_exponent=constants.weertman_sliding_law,
):
    u, τ = velocity, basal_stress
    K, m = sliding_coefficient, sliding_exponent
    return (K / (m + 1) * inner(τ, τ) ** ((m + 1) / 2) - inner(τ, u)) * dx


def IceShelf(**kwargs):
    if (variant := kwargs.get("variant", "legacy")) == "legacy":
        return legacy.ice_shelf.IceShelf(**kwargs)

    if variant == "primal":
        return Model([viscous_power, gravity_power_floating])
    if variant == "dual":
        return Model([viscous_power_dual, -gravity_power_floating])


def IceStream(**kwargs):
    if (variant := kwargs.get("variant", "legacy")) == "legacy":
        return legacy.ice_stream.IceStream(**kwargs)

    if variant == "primal":
        return Model([viscous_power, friction_power, gravity_power])
    if variant == "dual":
        return Model([viscous_power_dual, friction_power_dual, -gravity_power])
