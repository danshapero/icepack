# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: firedrake
#     language: python
#     name: firedrake
# ---

# %% [markdown]
# # Synthetic ice shelf
#
# In this demo, we'll show how to simulate the evolution of a floating ice shelf.
# The example that we'll show is an example of a model *spin-up*.
# In a spin-up experiment, the objective is to obtain a physically plausible state of some system from an initial guess by simulating its evolution for a long time.
# For example, it's common to spin up climate models from a very rough initial guess for several thousand years to obtain a representative state of the atmosphere and oceans for the epoch you're interested in.
#
# In our case, we'll use an idealized ice shelf geometry and a rough guess for the initial ice thickness.
# Then we'll solve the coupled mass and momentum balance equations until the system is close to a steady state.
# In our case, that will take about 250 years of model time and (at least on my laptop) only a few minutes of computer time.
# Unlike the ice sheet demo, the velocity of an ice shelf solves a nonlinear differential equation that we'll have to solve at the same time as the mass balance equation.
#
# As with the synthetic ice sheet demo, the whole simulation can be divided into three parts:
#
# * Define the shape of the ice shelf and get a triangulation of the interior.
# * Define the initial guess for the ice thickness and velocity, and set a value of the rheology and accumulation rate.
# * Set the total simulation time and the number of time steps, and then iteratively update the ice thickness and velocity at each time step.
#
# We saw this workflow in the last demo. In later demos we'll see some variations on this procedure -- incorporating real data, comparing different physics, and so forth -- but the essential idea is the same throughout.

# %%
import firedrake
from firedrake import Constant, as_vector, inner, dx, ds
import irksome
import icepack, icepack.plot
import numpy as np
from numpy import pi as π
import tqdm.auto as tqdm
import gmsh

# %% [markdown]
# ### Geometry
#
# First we need to define the geometry of the ice shelf.
# Although we'll be solving a synthetic problem, we'll try to use a more-or-less realistic shape.
# The inflow boundary will be a circular arc centered at the origin with a radius of 200 km.
# The outflow boundary will be another circular arc with a much higher radius.
#
# In the first two demos, we used one of firedrake's built-in functions to create the geometry.
# For more complicated shapes you'll need to use a mesh generator, a program that turns a description of the boundary of a spatial domain into a triangulation of the interior.
# Two of the more popular 2D mesh generators are [gmsh](http://gmsh.info/) and [Triangle](https://www.cs.cmu.edu/~quake/triangle.html).
# In this case we'll use gmsh because we can create the input file entirely in Python.
#
# We'll first define the mesh radius and the spacing for the mesh cells.

# %%
gmsh.initialize()

R = 200e3
δx = 5e3

# %% [markdown]
# Next, we'll create an empty geometry and add some points to it.
# The points `x1`, `x2` will represent the left and right endpoints of the mesh.
# The points `center1`, `center2` will not actually be contained in the mesh, but rather define the centers of the two circular arcs.
# Finally, we'll add the circular arcs.

# %%
geometry = gmsh.model.geo

x1 = geometry.add_point(-R, 0, 0, δx)
x2 = geometry.add_point(+R, 0, 0, δx)

center1 = geometry.add_point(0, 0, 0, δx)
center2 = geometry.add_point(0, -4 * R, 0, δx)

arcs = [
    geometry.add_circle_arc(x1, center1, x2),
    geometry.add_circle_arc(x2, center2, x1)
]

# %% [markdown]
# Now that we've added the geometric elements of our domain, we also need to tell gmsh about how all the arcs are connected to each other and how they're oriented.
# This connectivity data is called the mesh *topology*.
# The physical groups are added so that gmsh will tag each geometric entity with a number that we can use to set different boundary conditions.

# %%
line_loop = geometry.add_curve_loop(arcs)
plane_surface = geometry.add_plane_surface([line_loop])

physical_lines = [geometry.add_physical_group(1, [arc]) for arc in arcs]
physical_surface = geometry.add_physical_group(2, [plane_surface])

# %% [markdown]
# To get a mesh, we need to (1) synchronize the geometry model in order to add all its elements into an internal data structure for gmsh, (2) generate the triangular mesh, and (3) write it out to a file.
# We can also finalize gmsh in order to save some memory, although that isn't mandatory.

# %%
geometry.synchronize()
gmsh.model.mesh.generate(2)
gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
gmsh.write("ice-shelf.msh")
gmsh.finalize()

# %% [markdown]
# The terminal output from gmsh gives us some diagnostics, like how many vertices and triangles the mesh contains.
# This is where gmsh will report if something went wrong like a degenerate input geometry.
# If these steps feel confusing, don't worry -- we will only rarely need to create meshes by hand this way.
# It's more common to start with a digitized glacier outline in the form of a shapefile or a GeoJSON file.
# Icepack includes routines in the `meshing` module to automatically generate a mesh from vector data.
# We'll see how to use those routines in later tutorials.
#
# To load the mesh we pass the filename to the function `firedrake.Mesh`.
# This function will determine the mesh format based on the file extension; it works for meshes that were generated by Triangle or other programs as well.

# %%
mesh = firedrake.Mesh("ice-shelf.msh")

# %% [markdown]
# The colors in the figure below show how gmsh tagged the calving terminus with ID 2 and the inflow boundary as 1.
# This is the same as how Firedrake adds tags for each side of the square geometry that we used in the first demo.
# These numeric tags help us define Dirichlet (inflow) and Neumann (terminus) boundary conditions where they apply.

# %%
fig, axes = icepack.plot.subplots()
firedrake.triplot(mesh, axes=axes)
axes.legend(loc="lower left");

# %% [markdown]
# In the demos for real glaciers that follow, we use all of the same tools.
# The main difference is that the boundary arcs are drawn by hand in a geographic information system, rather than defined programatically in Python.
# In the repository [glacier-meshes](https://github.com/icepack/glacier-meshes) I've included shapefiles of the outlines of several glaciers and a program to automate the translation of a shapefile into a .geo file using pygmsh.
# This will be used in the demo for the Larsen Ice Shelf.

# %% [markdown]
# ### Input data
#
# To mimic the state of a real ice shelf, we'll pick a few angles along the inflow boundary that represent the centerlines of the ice streams that feed the shelf.
# We'll then define velocity and thickness profiles along this inflow boundary.
# We don't have a great idea from the outset of what the steady state of the ice shelf is; it doesn't have a simple analytical expression in terms of the coordinates.
# Instead, we'll pick a somewhat arbitrary initial profile and evolve it towards steady state.
#
# Many ice shelves (Larsen, Ross, etc.) have several streams feeding them.
# Our synthetic glacier will be fed by four streams.
# We'll define the inlets by picking the angles around the inflow boundary where each inlet comes in from and the width in radians.
# You can re-run this notebook and change the values or the number of streams to whatever you like.

# %%
inlet_angles = π * np.array([-3/4, -1/2, -1/3, -1/6])
inlet_widths = π * np.array([1/8, 1/12, 1/24, 1/12])

# %% [markdown]
# Next, we'll come up with some rather arbitrary and un-physical input data.
# The basic idea is to make the thickness slope down as you go towards the calving terminus and away from the centerline of an inlet.
# Likewise the ice speed goes up as you go towards the calving terminus.
# We'll create a list of the perturbation thickness and velocity for each inlet and combine them all together at the end.
# See again the 0th demo for how to create bumps, ramps, and other building blocks for synthesizing fields with a desired spatial pattern.

# %%
x = firedrake.SpatialCoordinate(mesh)

u_in = 300
h_in = 350
hb = 100
dh, du = 400, 250

hs, us = [], []
for θ, ϕ in zip(inlet_angles, inlet_widths):
    x0 = R * as_vector((np.cos(θ), np.sin(θ)))
    v = -as_vector((np.cos(θ), np.sin(θ)))
    L = inner(x - x0, v)
    W = x - x0 - L * v
    Rn = 2 * ϕ / π * R
    q = firedrake.max_value(1 - (W / Rn)**2, 0)
    hs.append(hb + q * ((h_in - hb) - dh * L /R))
    us.append(firedrake.exp(-4 * (W/R)**2) * (u_in + du * L / R) * v)

# %% [markdown]
# To combine the expressions for the thickness and velocity of each inlet into expressions for the whole ice shelf, we'll take the maximum thickness at any point, and the sum of the velocities.

# %%
h_expr = firedrake.Constant(hb)
for h in hs:
    h_expr = firedrake.max_value(h, h_expr)
    
u_expr = sum(us)

# %% [markdown]
# These are merely algebraic expressions.
# To start modeling we need to interpolate these expressions to some function spaces defined over the mesh.

# %%
Q = firedrake.FunctionSpace(mesh, "CG", 2)
V = firedrake.VectorFunctionSpace(mesh, "CG", 2)

h_initial = firedrake.Function(Q).interpolate(h_expr)
u_initial = firedrake.Function(V).interpolate(u_expr)

# %% [markdown]
# The algebra might be a little opaque, but the plots of the initial data should be more illuminating.

# %%
fig, axes = icepack.plot.subplots()
axes.set_title("Thickness")
colors = firedrake.tripcolor(h_initial, axes=axes)
fig.colorbar(colors, orientation="horizontal");

# %%
fig, axes = icepack.plot.subplots()
axes.set_title("Velocity")
streamlines = firedrake.streamplot(u_initial, seed=1729, resolution=2e3, axes=axes)
fig.colorbar(streamlines, orientation="horizontal");

# %% [markdown]
# As the simulation progresses, the ice streams, as represented by areas with higher thickness, will spread and grow.

# %% [markdown]
# ### Modeling
#
# To start solving things, we need to first specify what physics problem we wish to solve.
# The ice shelf model has a more involved momentum balance equation.

# %%
momentum_balance = icepack.models.IceShelf(variant="primal")

# %%
momentum_balance.forms[0]

# %%
momentum_balance.forms[1]

# %% [markdown]
# An additional challenge is that we'll want a consistent starting velocity.
# We made up some initial guess for the starting ice velocity, but we'd like the velocity that we start our simulation from to be a solution of the momentum balance problem.
# So we'll first start with an initial solve just for the ice velocity.

# %% [markdown]
# We also need to fix the ice velocity along the inflow boundary.
# A boundary condition is a function that returns the boundary value, together with the name of the variable it applies to and a name for the IDs of the boundary segments.
# The mass balance equation already has an input called `inflow_ids`, so by using the same name here we only have to specify the inflow boundary once.

# %%
from icepack.models import boundary_condition
@boundary_condition(output="velocity", boundary="inflow_ids")
def velocity_bc(*, velocity_in):
    return velocity_in


# %%
momentum_balance += velocity_bc

# %% [markdown]
# The momentum balance and boundary condition is the first major part of the problem that we wish to solve.
# We also have to supply material constants.
# Here we set the fluidity of the ice (the $A$ in Glen's flow law) to be consistent with a temperature of -18 C.

# %%
T = firedrake.Constant(255.15)
A = icepack.rate_factor(T)

# %% [markdown]
# Next, we have to make a *function space* where the solution variables will live.
# In the ice sheet demo, the function space was simple: it was a single space $Q$ for the ice thickness.
# Here we're solving for both the velocity and thickness.
# Our total function space is the product of the velocity and thickness spaces:

# %%
Z = V * Q

# %% [markdown]
# We make functions from this mixed space $Z$ exactly as we do for ordinary spaces.
# We can then extract its components using the `.sub` method.
# Here I'm assigning the initial values for the velocity and thickness that we came up with before into the corresponding components of the full state variable $z$.

# %%
z = firedrake.Function(Z)
z.sub(0).assign(u_initial)
z.sub(1).assign(h_initial);

# %% [markdown]
# Next, we need to prepare all of the arguments that we'll pass, along with the model, to set up a solver.
# Here we store all the state and input variables in one dictionary called `fields`.
# You can always visualize the model graph to check if you're not sure that you got every required input and output variable.
# The solver will throw an error if you forgot one.
#
# An import part to remember here is that when we pull apart `z` in order to make the `fields` dictionary, we need to use the Function `firedrake.split`.
# This procedure splits up a function in a composite space into its constituent parts but what it gives you is a symbolic handle for each component that you can manipulate algebraically.
# Those symbolic handles are going to get passed into the model we created above.

# %%
u, h = firedrake.split(z)
outputs = {"velocity": u, "thickness": h}
inputs = {"fluidity": A, "velocity_in": u_initial, "inflow_ids": (1,)}
fields = dict(**outputs, **inputs)

# %% [markdown]
# Now we'll set up the solver.
# Here I've defined a dictionary of solver parameters to choose a good algorithm.
# The `Solver` function takes in the model, a dictionary of state variables, a dictionary of inputs, and any extra parameters describing the solution algorithm.
#
# **The quadrature degree setting and the solver parameters below need to get wrapped up nicely before we can release this.**

# %%
params = {
    "problem_parameters": {"form_compiler_parameters": {"quadrature_degree": 8}},
    "solver_parameters": {
        "snes_type": "newtonls",
        "snes_linesearch_type": "nleqerr",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
    },
}
solver = icepack.Solver(momentum_balance, fields, **params)

# %% [markdown]
# Finally we'll call the `.solve` method.
# This procedure will update $z$ in place.

# %%
solver.solve();

# %% [markdown]
# Now we can see how different the computed starting velocity field is.
# Here I'm accessing it with the `.sub` method again.

# %%
u_start = z.sub(0)

fig, axes = icepack.plot.subplots()
axes.set_title("Velocity")
streamlines = firedrake.streamplot(u_start, seed=1729, resolution=2e3, axes=axes)
fig.colorbar(streamlines, orientation="horizontal");

# %% [markdown]
# To project the state of the ice shelf forward in time, we'll solve the combined mass and momentum balance equations.
# We create the combined mass and momentum balance models by summing them together:

# %%
model = momentum_balance + icepack.models.MassBalance()

# %% [markdown]
# The addition of the mass balance model means that we need to provide two additional inputs: the mass sources and sinks and the inflow thickness.

# %%
fields |= {"sources": Constant(0.0), "thickness_in": h_initial}

# %% [markdown]
# The problem that we want to solve now is time-dependent.
# In addition to the model, state variables, and inputs, we also have to supply the desired timestep and what timestepping scheme we will use.
# Here I've chosen a timestep of 2 years and to use the backward Euler scheme.
# We could also use higher-order timestepping schemes, but that will come later.

# %%
final_time = 400.0
num_steps = 200
timestep = final_time / num_steps
method = irksome.BackwardEuler()
solver = icepack.Solver(
    model, fields, timestep=timestep, method=method, **params
)

# %% [markdown]
# Advancing the model forward is a simple Python loop.
# For a time-dependent problem, we use the method `.advance` to step the system state forward by one timestep.
# The `.advance` method modifies the solution variable `z` in place.
# If we want to study the whole time series of values, we can make a copy of `z` and store it in a list for analysis later.

# %%
zs = [z.copy(deepcopy=True)]
for step in tqdm.trange(num_steps):
    solver.advance()
    zs.append(z.copy(deepcopy=True))

# %% [markdown]
# Now let's look at an animation of how the ice thickness evolves.

# %%
# %%capture

fig, ax = icepack.plot.subplots()
ax.set_axis_off()

colors = firedrake.tripcolor(zs[0].sub(1), axes=ax, num_sample_points=4)
fn_plotter = firedrake.FunctionPlotter(mesh, num_sample_points=4)
def animate(z):
    colors.set_array(fn_plotter(z.sub(1)))


# %%
from matplotlib.animation import FuncAnimation
animation = FuncAnimation(fig, animate, tqdm.tqdm(zs), interval=1e3/30)

# %%
from IPython.display import HTML
HTML(animation.to_html5_video())

# %% [markdown]
# We can get a sense for how close the shelf is to steady state by looking at mass flux in, the mass flux out, and the ratio of the sum of the two to the flux out.

# %%
u, h = z.subfunctions
ν = firedrake.FacetNormal(mesh)

flux_in = firedrake.assemble(h * inner(u, ν) * ds((1,)))
flux_out = firedrake.assemble(h * inner(u, ν) * ds((2,)))

print(f"Flux in:  {flux_in / 1e9:+.3g} km³ / yr")
print(f"Flux out: {flux_out / 1e9:+.3g} km³ / yr")
print(f"Relative flux imbalance: {(flux_in + flux_out) / flux_out:.2e}")

# %% [markdown]
# ### Conclusion
#
# In the last demo, we saw how to model a synthetic ice sheet.
# Here we've shown a different example by modeling a synthetic ice shelf.
# If you want to experiment with this example a bit more, you can run this notebook yourself and:
#
# * change the curvature of the inflow boundary or the calving terminus
# * change the stream widths, thicknesses, or velocities
# * add a sinusoidal variation in the accumulation rate to approximate seasonal cycles
#
# In the next demo, we'll show how to use these functions for simulating a real ice shelf in the Antarctic Peninsula using observational data from satellites.
