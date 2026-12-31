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
# # Synthetic ice sheet
#
# In this demo we'll run an idealized experiment inspired by the paper [*Fjord insertion into continental margins
# driven by topographic steering of ice*](https://www.nature.com/articles/ngeo201) by Kessler et al. (2008).
# This paper simulated the evolution of a large ice sheet over several millennia.
#
# In any simulation of a glacier there's a choice to make about what momentum balance equation to use.
# The most physically accurate but most expensive choice is to use the Stokes equations.
# Here we'll instead show a simplification of the Stokes equations called the *shallow ice approximation* (SIA).
# The shallow ice approximation assumes that (1) the glacier is much thinner than it is long, and (2) that the $xz$ and $yz$ components of the strain rate tensor are much larger than the other components.
# This can be a good approximation for slow land-terminating glaciers and continental ice sheets.
# It's not a good approximation for fast-flowing outlet glaciers and ice streams.
# SIA does have one major advantage which makes it popular as a starting point for learning about ice flow modeling.
# Most momentum balance models require you to solve a nonlinear system of partial differential equations to compute the ice velocity $u$.
# SIA instead specifies the velocity at a point as a function of the thickness $h$ and surface slope $\nabla s$ at that point.
# We can then take the mass balance equation and substitute the velocity in it for the SIA velocity.
# What we're left with is a single evolution equation for the ice thickness.
#
# In this tutorial, we'll look at how to simulate a continental ice sheet using the shallow ice approximation.
# The whole simulation can be divided into three parts:
#
# * Define the shape of the ice sheet and get a triangulation of the interior.
# * Define the initial guess for the ice thickness and set a value of the rheology and accumulation rate.
# * Set the total simulation time and the number of time steps, and then iteratively update the ice thickness at each time step.
#
# This is a pretty common workflow for a predictive model.
# We'll also show how to apply parameterizations for one input variable as a function of others.
# In this case, we'll write the surface mass balance (accumulation - melt rate) as a function of the surface elevation $s$.
# In later tutorials, we'll show how to use other momentum balance models besides SIA, and we'll show how to couple to other models like erosion.

# %%
import numpy as np
import tqdm.auto as tqdm
import firedrake
from firedrake import sqrt, exp, min_value, max_value, Constant, Function, dx
import irksome
import icepack
import icepack.plot
import matplotlib.pyplot as plt
import networkx
from matplotlib.animation import FuncAnimation
from IPython.display import HTML

# %% [markdown]
# ### Geometry
#
# The model domain is a circle 250 km wide, but with a 1km-high ridge at a radius of 200 km.
# This ridge is punctuated by four valleys of varying depths from which ice streams form.
#
# In the first demo, we used one of Firedrake's built-in functions to create the geometry.
# Here, we'll use a different built-in function to create a circular mesh.
# We'll then scale the coordinates to the desired radius of 250 km.

# %%
mesh = firedrake.UnitDiskMesh(5)
R = 250e3
mesh.coordinates.dat.data[:] *= R

# %% [markdown]
# In the previous notebook, we used matplotlib to create figure and axis objects.
# In this and the following notebooks, we'll instead use a wrapper function in icepack that equalizes the aspect ratio of plots and sets the axis labelling to work better for domains that are usually on the scale of hundreds of kilometers.

# %%
fig, axes = icepack.plot.subplots()
firedrake.triplot(mesh, axes=axes)
axes.set_title("Mesh");

# %% [markdown]
# ### Input data
#
# To create the input data for the model we need to define expressions for the ice bed, surface, thickness, velocity, and accumulation rate.
# We'll then interpolate these expressions to function spaces.
# One function space, $Q$, will be for scalar fields, such as elevation and ice thickness.

# %%
degree = 2
cg = firedrake.FiniteElement("CG", "triangle", degree)
Q = firedrake.FunctionSpace(mesh, cg)

# %% [markdown]
# To build up an expression for the bed toporaphy, we'll use the bump and ramp functions that we showed in the 0th tutorial.
# The expression for the bed topography is complex and a little messy; when we wrote this tutorial in the first place, it took a few hours and lots of trial and error.
# We'll show how the bed topography was built up in several stages in order to help you understand it better.
# First let's define some variables and functions.

# %%
x, y = firedrake.SpatialCoordinate(mesh)
r = sqrt(x**2 + y**2)

# Plateau elevation
b_base = Constant(400)

# Max elevation
b_max = Constant(1400)

# Radius of the plateau interior
ro = Constant(125e3)

# Radius of the ridge
Ro = Constant(200e3)

def tanh(z):
    return (exp(z) - exp(-z)) / (exp(z) + exp(-z))

def θ(z):
    return (tanh(z) + 1) / 2

def sech(z):
    return 2 / (exp(z) + exp(-z))


# %% [markdown]
# The next step is to make a plateau on which the ice sheet will sit.

# %%
a = Constant(50e3)
ξ = (sqrt(x**2 + y**2) - ro) / a

b_expr_plateau = b_base * (1 - θ(3 * ξ))
b = Function(Q).interpolate(b_expr_plateau)

fig, axes = icepack.plot.subplots()
kw = {"vmin": -600, "vmax": +1200}
colors = firedrake.tripcolor(b, axes=axes, **kw)
fig.colorbar(colors, label="meters above sea level")
axes.set_title("Bed Plateau");

# %% [markdown]
# Next we'll add a ridge that runs along the edge of the plateau.

# %%
ζ = (r - Ro) / Ro

b_expr_ridge = (b_max - b_base) * sech(3 * ξ)
b_expr = b_expr_plateau + b_expr_ridge
b = Function(Q).interpolate(b_expr)

fig, axes = icepack.plot.subplots()
contours = firedrake.tripcolor(b, axes=axes, **kw)
fig.colorbar(contours, label="meters above sea level")
axes.set_title("Bed Plateau and Ridge");

# %% [markdown]
# Finally, we'll cut valleys into the ridge to get bed topography similar to the one in Kessler et al. (2008).

# %%
ρ1 = Constant(1 / 4)
μ1 = 1 - ρ1 * θ(3 * (x - ro / 4) / a) * sech(2 * y / a)

ρ2 = Constant(3 / 8)
μ2 = 1 - ρ2 * θ(3 * (y - ro / 4) / a) * sech(2 * x / a)

ρ3 = Constant(1 / 2)
μ3 = 1 - ρ3 * θ(3 * (-x + ro / 4) / a) * sech(2 * y / a)

ρ4 = Constant(5 / 8)
μ4 = 1 - ρ4 * θ(3 * (-y + ro / 4) / a) * sech(2 * x / a)

μ = μ1 * μ2 * μ3 * μ4

S = 480 / (1 - Ro / R)

b_expr_valleys = (b_max - b_base) * sech(3 * ξ) * μ - θ(5 * ζ) * S * ζ
b_expr = b_expr_plateau + b_expr_valleys
b = Function(Q).interpolate(b_expr)

fig, axes = icepack.plot.subplots()
colors = firedrake.tripcolor(b, axes=axes, **kw)
fig.colorbar(colors, label="meters above sea level")
firedrake.tricontour(b, levels=[0, 10], axes=axes)
axes.set_title("Bed Plateau, \n Ridge, and Valleys");

# %% [markdown]
# Now we'll put an initial ice sheet on this bed.
# We'll start with one that is simply a half sphere.
# This is arbitrary and un-physical, but it will give us a starting point from which to evolve the ice sheet.

# %%
# Surface elevation
max_radius = Constant(195e3)
s_max = Constant(2.4e3)
dome = max_value(s_max * (1 - (x**2 + y**2) / max_radius**2), b)
s_initial = Function(Q).interpolate(dome)

# Thickness
h_initial = Function(Q).interpolate(max_value(s_initial - b, 0))

# %%
fig, axes = icepack.plot.subplots()
colors = firedrake.tripcolor(s_initial, axes=axes)
fig.colorbar(colors, label="meters above sea level")
axes.set_title("Initial Ice \n Surface Elevation");

# %%
fig, axes = icepack.plot.subplots()
colors_b = firedrake.tripcolor(b, axes=axes)
levels = np.linspace(100, 2300, 13)
contours_h = firedrake.tricontour(h_initial, levels, axes=axes, cmap="Blues")
fig.colorbar(colors_b, label="meters")
axes.set_title("Initial Ice Thickness Contours \n overlain on Bed Surface");

# %% [markdown]
# ### Modeling
#
# To actually start solving things, we need to make two objects.
# First, we need to specify what physics problem to solve.
# The model that we want combines the shallow ice approximation, a simplification of the full momentum balance, with the mass balance equation.
# Here we're specifying that we want the variant of the shallow ice approximation that solves only for the ice thickness.
# There are other variants of the model which we'll explore in later demos.

# %%
shallow_ice = icepack.models.ShallowIce(variant="thickness")
mass_balance = icepack.models.MassBalance()

# %% [markdown]
# The full model is the sum of its parts.

# %%
model = shallow_ice + mass_balance

# %% [markdown]
# A model is made up of a set of variational forms, which are the differential equations we wish to solve, and equations, which parameterize one or more of the inputs to those forms.
# Every variational form and equation has a description which yo u can print out in a notebook to see more information about it.
# The shallow ice model has one variational form, the mass balance equation:

# %%
model.forms[0]

# %% [markdown]
# And it has two equations, one which sets the ice velocity:

# %%
[eqn for eqn in model.equations if "velocity" in eqn.name][0]

# %% [markdown]
# And another, sort of trivial equation which sets the surface elevation as just the sum of the bed elevation and thickness:

# %%
[eqn for eqn in model.equations if "surface" in eqn.name][0]

# %% [markdown]
# Later, we'll see other more involved models with more forms and equations.
# One thing to observe here is that the shallow ice velocity equation has several parameters with default values, like the density, gravity, and flow law exponent.
# If you wanted to simulate, for example, ice on Mars, you could pass a different value for the gravitational constant.
#
# To see how all the forms and equations fit together, we can visualize the model's *graph*.
# A model's graph shows you what the inputs and outputs are, but it also shows you derived or intermediate fields.

# %%
fig, ax = plt.subplots()
networkx.draw_networkx(model.graph, ax=ax);

# %% [markdown]
# We want to keep the initial thickness around so that we can compare the final thickness to it.
# So we'll make a copy of the initial thickness, and this will be the variable that we'll evolve in time.

# %%
h = h_initial.copy(deepcopy=True)

# %% [markdown]
# The final piece of input we need is the accumulation rate.
# The accumulation rate is negative at low elevations and positive at high elevations.
# Here we'll assume it's piecewise linear above and below the equilibrium line altitude.

# %%
a_max = Constant(1.0)
ela = Constant(1800.0)
δa_δs = Constant(1e-3)
s = b + h
a_expr = min_value(a_max, δa_δs * (s - ela))
a = firedrake.Function(Q).interpolate(a_expr)

# %%
fig, ax = icepack.plot.subplots()
colors = firedrake.tripcolor(a, vmin=-1.0, vmax=+1.0, cmap="RdBu", axes=ax)
fig.colorbar(colors);

# %% [markdown]
# Then we'll pack the thickness, the bed topography, and the accumulation rate into a dictionary of all the fields that we need.
# Finally the model will create the variational form.

# %%
T = Constant(254.15)
fields = {"thickness": h}
inputs = {"bed": b, "sources": a, "fluidity": icepack.rate_factor(T)}

# %% [markdown]
# **The cell below needs to get wrapped up nicely before we can release this.**

# %%
lower, upper = firedrake.Function(Q), firedrake.Function(Q)
upper.assign(+np.inf)

params = {
    "problem_parameters": {
        "stage_type": "value",
        "basis_type": "Bernstein",
        "bounds": ("stage", lower, upper),
        "form_compiler_parameters": {"quadrature_degree": 6},
    },
    "solver_parameters": {
        "snes_type": "vinewtonrsls",
        "snes_linesearch_type": "secant",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
        "snes_monitor": ":sia-test.log",
    },
}

# %% [markdown]
# Next, we create a solver which will advance the thickness forward in time for us.
# Here we use the software package Irksome, which implemented implicit Runge-Kutta methods on top of Firedrake.
# An Irksome timestepper needs a few pieces of data: the variational form; what method you intend to use; a variable for the total elapsed time of the simulation; the timestep; the field to be solved for; and any parameters that specify how we should solve the nonlinear system of equations.

# %%
method = irksome.BackwardEuler()
final_time = 50e3
num_steps = 500
timestep = final_time / num_steps

solver = icepack.Solver(
    model, fields, inputs, timestep=timestep, method=method, **params
)

# %% [markdown]
# Finally, the timestepping loop.
# Here I'm using an external packaged called `tqdm` which will show us a progress bar.
# This isn't necessary but it helps you to know whether you have time to put on a fresh pot of coffee.
# Here we're collecting all of the thicknesses into a list so that we can analyze the whole time series later.

# %%
hs = [h.copy(deepcopy=True)]
for step in tqdm.trange(num_steps):
    solver.advance()
    hs.append(h.copy(deepcopy=True))
    a.interpolate(a_expr)

# %% [markdown]
# The first thing that we should look at is how the total volume of ice in the system is changing in time.
# By about 50,000 years in, the relative change in volume from one step to the next is less than $10{}^{-6}$.

# %%
volumes = np.array([firedrake.assemble(h * dx) for h in tqdm.tqdm(hs)]) / 1e9

# %%
fig, ax = plt.subplots()
times = np.linspace(0, final_time, num_steps + 1)
ax.set_xlabel("Time (years)")
ax.set_ylabel("Ice volume (km³)")
ax.plot(times, volumes / 1e9);

# %% [markdown]
# ### Visualization
#
# The acronym "CFD" officially stands for "computational fluid dynamics" and unofficially for "colorful fluid dynamics".
# Here I'll show you how to make a movie of a simulation result.
# As always, we need to make a figure and an axis object.
# Next we'll make a color plot of the initial ice thickness using the Firedrake wrapper around matplotlib's `tripcolor` function.
# We'll capture the result of the color plot into a variable `colors`, which we'll need in a moment.

# %%
# %%capture

fig, ax = icepack.plot.subplots()
ax.set_axis_off()

kw = {"vmin": 0, "vmax": 3e3, "num_sample_points": 4}
colors = firedrake.tripcolor(hs[0], axes=ax, **kw)
fig.colorbar(colors);

# %% [markdown]
# If we had to call `tripcolor` for every frame of the animation, it would take a frustratingly long time to render.
# Instead, we can provide updated values of the thickness in each step and pass them to `colors`.
# The variable `fn_plotter` that we make next will quickly evaluate the thickness in each cell.
# The `animate` function feeds the updated thicknesses we get from `fn_plotter` to `colors` in each frame.

# %%
fn_plotter = firedrake.FunctionPlotter(mesh, num_sample_points=4)
def animate(h):
    colors.set_array(fn_plotter(h))


# %% [markdown]
# To make an animation, we need to specify (1) a figure containing the initial canvas, (2) the function describing what to do in each frame, (3) an iterable object containing the data that this function needs to draw something new, and (4) the framerate in milliseconds.
# Here we're using the list of thicknesses as the iterable object and the `animate` function that we defined above.
# I'm passing the list of thicknesses through `tqdm` so that we can see how long the animation will take to render.
# I've taken the frame rate to be 60 frames per second.

# %%
frames_per_sec = 60
animation = FuncAnimation(fig, animate, tqdm.tqdm(hs), interval=1e3 / frames_per_sec)

# %% [markdown]
# Finally, we need to render the animation.
# Here I'm rendering it directly into the notebook, but you can also save it to a file.

# %%
HTML(animation.to_html5_video())
