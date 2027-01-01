import numpy as np
import tqdm
import irksome
from irksome import Dt
import firedrake
from firedrake import (
    Constant, inner, max_value, min_value, grad, dx, ds, dS, avg, jump
)
import ufl
import icepack
from icepack.models import ShallowIce, MassBalance


def test_dome_problem():
    mesh = firedrake.UnitDiskMesh(4)
    radius = 250e3
    mesh.coordinates.dat.data[:] *= radius

    x = firedrake.SpatialCoordinate(mesh)

    cg1 = firedrake.FiniteElement("CG", "triangle", 1)
    Q = firedrake.FunctionSpace(mesh, cg1)
    h = firedrake.Function(Q)

    b = Constant(0.0)
    a = Constant(0.0)

    R = Constant(radius / 4)
    h_0 = Constant(1e3)
    h_expr = h_0 * max_value(0, 1 - inner(x, x) / R**2)
    h.interpolate(h_expr)
    print(firedrake.assemble(h * dx))

    T = Constant(268.15)
    A = icepack.rate_factor(T)

    fields = {"thickness": h, "bed": b, "sources": 0.0, "fluidity": A}
    model = ShallowIce(variant="thickness") + MassBalance(variant="nonnegative")

    final_time = 1000.0
    num_steps = 200
    timestep = final_time / num_steps
    method = irksome.BackwardEuler()
    solver = icepack.Solver(model, fields, method=method, timestep=timestep)

    for step in tqdm.trange(num_steps):
        solver.advance()

    print(firedrake.assemble((h - h_expr) * dx) / firedrake.assemble(h_expr * dx))
