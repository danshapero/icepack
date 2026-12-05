import firedrake
from firedrake import Constant, inner, div, dx
from icepack.models import minimization_equation, variational_equation


def test_mixed_diffusion_equation():
    description = r"""
    The potential equation
    $$\nabla\cdot u = f, \quad k^{-1}u + \nabla\phi = 0$$
    """
    @minimization_equation(outputs=["potential", "flux"], description=description)
    def action(*, potential, flux, conductivity, sources):
        φ, u = potential, flux
        k, f = conductivity, sources
        return (0.5 * inner(u, u) / k - φ * div(u) + f * φ) * dx

    assert set(action.inputs) == {"conductivity", "sources"}
    assert set(action.outputs) == {"potential", "flux"}

    mesh = firedrake.UnitDiskMesh(5)
    dg0 = firedrake.FiniteElement("DG", "triangle", 0)
    rt1 = firedrake.FiniteElement("RT", "triangle", 1)
    Q = firedrake.FunctionSpace(mesh, dg0)
    V = firedrake.FunctionSpace(mesh, rt1)
    Z = V * Q
    z = firedrake.Function(Z)
    u, φ = firedrake.split(z)

    k = Constant(1.0)
    f = Constant(1.0)
    F = action.form(potential=φ, flux=u, conductivity=k, sources=f)
    firedrake.solve(F == 0, z)

    x, y = firedrake.SpatialCoordinate(mesh)
    exact = 0.25 * (1 - x**2 - y**2)
    u, φ = z.subfunctions
    relative_error = firedrake.norm(φ - exact) / firedrake.norm(exact)
    print(relative_error)
    assert relative_error < 5e-2
