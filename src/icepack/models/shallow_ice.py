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
from firedrake import inner, grad, dx
from .model import equation, variational_form, get_test_function
from . import legacy


_sia_description = r"""
The shallow ice approximation (SIA) is a momentum balance model for glaciers
that applies when the ice is thin and when the $xz$ and $yz$ components of the
strain rate tensor are much larger than the others. It works best deep in the
interior of ice sheets, for glaciers flowing over hard beds. The SIA velocity
is locally a function of the ice thickness and driving stress. If the driving
stress is
$$\tau = -\rho_Igh\nabla s$$
where $h$ is the thickness and $s$ the surface elevation, then the shallow ice
velocity is
$$u = \frac{2hA}{n + 2}|\tau|^{n - 1}\tau$$
where $A$ is the fluidity and $n$ is the flow law exponent.
"""


@equation(output="velocity", description=_sia_description)
def shallow_ice_velocity(
    *, thickness, surface, fluidity, density, gravity, flow_law_exponent
):
    h, s = thickness, surface
    A, ρ, g, n = fluidity, density, gravity, flow_law_exponent

    τ = -ρ * g * h * grad(s)
    return 2 * h * A / (n + 2) * τ**(n - 1) * τ


def ShallowIce(*args, **kwargs):
    return legacy.shallow_ice.ShallowIce(*args, **kwargs)
