from collections.abc import Callable
from dataclasses import dataclass
import inspect
import firedrake


@dataclass
class Equation:
    output: str
    inputs: list[str]
    function: Callable


@dataclass
class VariationalEquation:
    output: str | list[str]
    inputs: list[str]
    function: Callable
    description: str


@dataclass
class MinimizationEquation:
    output: str | list[str]
    inputs: list[str]
    function: Callable
    description: str


def variational_equation(*, output, description):
    r"""A decorator for creating a VariationalEquation that wraps an ordinary
    Python function"""
    def decorator(function):
        parameters = inspect.signature(function).parameters
        msg = "All parameters must be keyword-only!"
        assert all([p.kind == p.KEYWORD_ONLY for p in parameters.values()]), msg
        inputs = [param.name for param in parameters.values()]

        return VariationalEquation(
            output=output, inputs=inputs, function=function, description=description
        )

    return decorator


def minimization_equation(*, output, description):
    r"""A decorator for creating a MinimizationEquation that wraps an ordinary
    Python function"""
    def decorator(function):
        parameters = inspect.signature(function).parameters
        msg = "All parameters must be keyword-only!"
        assert all([p.kind == p.KEYWORD_ONLY for p in parameters.values()]), msg
        inputs = [param.name for param in parameters.values()]

        return MinimizationEquation(
            output=output, inputs=inputs, function=function, description=description
        )

    return decorator


_mass_balance_text = r"""
The evolution law for ice thickness $h$ as a function of ice velocity $u$ and
mass balance rate $\dot a$. The strong form of the problem is

$$\frac{\partial h}{\partial t} + \nabla\cdot hu = \dot a$$

On the inflow boundary, we have to provide an inflow thickness.

This conservation law is defined for $h$ in CG or DG spaces. If the thickness
is in a DG space, we use the upwind numerical flux.
"""


@variational_equation(output="thickness", description=_mass_balance_text)
def mass_balance(
    *, thickness, velocity, accumulation, thickness_inflow, inflow_ids
):
    h, u, a, h_in = thickness, velocity, accumulation, thickness_inflow
    φ = get_test_function(h)
    mesh = ufl.domain.extract_unique_domain(h)
    n = firedrake.FacetNormal(mesh)

    F_cells = (Dt(h) * φ - h * inner(grad(u), grad(φ)) - a * φ) * dx

    q = h * max_value(0, inner(u, n))
    F_facets = jump(q) * jump(φ) * dS

    F_outflow = q * φ * ds
    F_inflow = h_in * min_value(0, inner(u, n)) * φ * ds(inflow_ids)

    return F_cells + F_facets + F_outflow + F_inflow


constitutive_law_text = r"""
The power-law relation between the membrane stress tensor $M$ and the strain
rate tensor $\dot\varepsilon$. Here we need a bit of notation. We first define
a dimensionless rank-4 tensor $\mathscr A$ which acts on rank-2 tensors like so:

$$\mathscr{A}M = \frac{M - \frac{1}{d + 1}\text{tr}(M)I}{2}$$

We then define the $\mathscr{A}$-norm of a tensor $M$:

$$|M|_{\mathscr A}^2 = \mathscr AM : M.$$

Then the membrane stress is the minimizer of

$$P(M, \dot\varepsilon) = \frac{2A}{n + 1}|M|_{\mathscr A}^{n + 1} - M : \dot\varepsilon(u).$$
"""


# TODO: What are we going to do for composite flow laws? There has to be one
# exponent for each term.
@minimization_equation(
    output="membrane_stress",
    description=constitutive_law_text,
)
def constitutive_law(
    *, membrane_stress, velocity, fluidity, thickness, flow_law_exponent
):
    M, u, A, h, n = (
        membrane_stress, velocity, fluidity, thickness, flow_law_exponent
    )

    mesh = ufl.domian.extract_unique_domain(M)
    d = mesh.geometric_dimension

    # Here we have to do some ugly special-case handling so that we get the
    # correct expression for `|M|^{n + 1}` when `n` is an odd integer
    M_2 = (inner(M, M) - tr(M)**2 / (d + 1)) / 2
    M_n = M_2 ** ((n + 1) / 2)
    if n == 1:
        M_n = M_2
    elif isinstance(n, int) and n % 2 == 1:
        M_n = M_2 ** ((n + 1) // 2)

    ε = sym(grad(u))
    return h * (2 * A * M_n / (n + 1) - inner(M, ε)) * dx
