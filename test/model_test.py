import firedrake
from icepack.models import minimization_equation, variational_equation


def test_equation_construction():
    description = r"""
    The potential equation
    $$\nabla\cdot u = f, \quad k^{-1}u + \nabla\phi = 0$$
    """
    @minimization_equation(outputs=["potential", "flux"], description=description)
    def action(*, potential, flux, conductivity):
        φ, u = potential, flux
        k = conductivity
        return (0.5 * inner(u, u) / k + φ * div(u)) * dx

    assert set(action.inputs) == {"conductivity"}
    assert set(action.outputs) == {"potential", "flux"}
