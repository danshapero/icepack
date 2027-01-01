import pytest
from icepack.models import (
    LowerBound,
    Model,
    boundary_condition,
    equation,
    variational_form,
)
from icepack.models.model import ModelError


@variational_form(outputs="h")
def mass(*, h, u, a):
    return None


@equation(output="u")
def velocity(*, h, s):
    return None


@equation(output="s")
def surface(*, h, b):
    return None


def test_model_attributes():
    model = Model([mass], [velocity, surface])
    assert model.outputs == ["h"]
    assert set(model.inputs) == {"a", "b"}
    assert set(model.derived) == {"u", "s"}
    assert [eqn.name for eqn in model.equations] == ["surface", "velocity"]


def test_empty_model():
    model = Model([])
    assert model.inputs == []
    assert model.outputs == []
    assert model.derived == []


def test_input_order_is_signature_order():
    assert mass.inputs == ("u", "a")


def test_duplicate_form_names():
    with pytest.raises(ModelError, match="unique"):
        Model([mass, mass])


def test_form_variable_name_clash():
    @equation(output="b")
    def bed(*, mass):
        return None

    with pytest.raises(ModelError, match="both a variable and a"):
        Model([mass], [bed])


def test_equation_eliminates_state_variable():
    @equation(output="h")
    def thickness(*, s, b):
        return None

    with pytest.raises(ModelError, match="State variable `h`"):
        Model([mass], [thickness])


def test_two_equations_same_output():
    @equation(output="s")
    def other_surface(*, b):
        return None

    with pytest.raises(ModelError, match="more than one equation"):
        Model([mass], [velocity, surface, other_surface])


def test_cycle():
    @equation(output="a")
    def f(*, c):
        return None

    @equation(output="c")
    def g(*, a):
        return None

    with pytest.raises(ModelError, match="acyclic"):
        Model([mass], [f, g])


def test_bad_signatures():
    with pytest.raises(ModelError, match="keyword-only"):
        @equation(output="x")
        def f(y):
            return None

    with pytest.raises(ModelError, match="its own output"):
        @equation(output="x")
        def g(*, x):
            return None

    with pytest.raises(ModelError, match="doesn't take outputs"):
        @variational_form(outputs=["x", "y"])
        def h(*, x):
            return None


def test_missing_values():
    model = Model([mass], [velocity, surface])
    with pytest.raises(ModelError, match=r"No values supplied for"):
        model.form(h=None, a=None)


def test_misspelled_arguments():
    @variational_form(outputs="thickness")
    def mass_balance(*, thickness, velocity, accumulation):
        return None

    model = Model([mass_balance])
    with pytest.raises(ModelError) as excinfo:
        model.form(thicknes=None, velocity=None, acumulation=None)

    msg = str(excinfo.value)
    assert "'thickness'" in msg and "'accumulation'" in msg
    assert "`thicknes` -> `thickness`" in msg
    assert "`acumulation` -> `accumulation`" in msg


def test_missing_arguments_without_close_match():
    model = Model([mass], [velocity, surface])
    with pytest.raises(ModelError) as excinfo:
        model.form(h=None, a=None, unrelated=None)
    assert "misspellings" not in str(excinfo.value)


@variational_form(outputs="velocity")
def momentum(*, velocity, thickness, gravity=9.81):
    return gravity


def test_equation_defaults():
    @equation(output="velocity")
    def sliding(*, thickness, exponent=3):
        return thickness**exponent

    @variational_form(outputs="thickness")
    def mass(*, thickness, velocity):
        return velocity

    model = Model([mass], [sliding])
    assert model.inputs == ["exponent"]
    assert model.defaults == {"exponent": 3}
    assert model.form(thickness=2.0) == 8.0
    assert model.form(thickness=2.0, exponent=1) == 2.0


def test_shared_defaults():
    @variational_form(outputs="temperature")
    def heat(*, temperature, velocity, gravity=9.81):
        return 0.0

    assert Model([momentum, heat]).defaults == {"gravity": 9.81}


def test_required_overrides_default():
    @variational_form(outputs="temperature")
    def heat(*, temperature, velocity, gravity):
        return 0.0

    model = Model([momentum, heat])
    assert model.defaults == {}
    with pytest.raises(ModelError, match=r"No values supplied for \['gravity'\]"):
        model.form(velocity=1.0, thickness=1.0, temperature=1.0)


def test_inconsistent_defaults():
    @variational_form(outputs="temperature")
    def heat(*, temperature, velocity, gravity=9.8):
        return 0.0

    with pytest.raises(ModelError, match="Inconsistent default values for `gravity`"):
        Model([momentum, heat])


def test_bad_defaults():
    with pytest.raises(ModelError, match="default values for outputs"):
        @variational_form(outputs="x")
        def f(*, x=0.0, y):
            return None

    for value in [[], "1", None, (1, 2)]:
        with pytest.raises(ModelError, match="aren't numbers"):
            @equation(output="x")
            def g(*, y=value):
                return None


def test_misspelled_optional_argument():
    model = Model([momentum])
    with pytest.raises(ModelError) as excinfo:
        model.form(velocity=1.0, thickness=1.0, gravty=9.8)
    assert "`gravty` -> `gravity`" in str(excinfo.value)

    # Unrelated extra arguments are still fine
    assert model.form(velocity=1.0, thickness=1.0, accumulation=1.0) == 9.81


@boundary_condition(output="h", boundary="inflow_ids")
def thickness_bc(*, h_in):
    return h_in


def test_boundary_condition_graph():
    model = Model([mass], [velocity, surface], [thickness_bc])
    assert model.outputs == ["h"]
    assert set(model.inputs) == {"a", "b", "h_in", "inflow_ids"}
    assert "`h_in`, `inflow_ids` → `h`" in thickness_bc._repr_markdown_()

    # Forms need the BC inputs too, so you can't forget to apply the BCs
    with pytest.raises(ModelError, match="No values supplied for"):
        model.form(h=None, a=None, b=None)


def test_boundary_condition_output_not_state():
    @boundary_condition(output="u", boundary="inflow_ids")
    def velocity_bc(*, u_in):
        return u_in

    # `u` is derived in the first model and an input in the second
    for equations in ([velocity, surface], []):
        with pytest.raises(ModelError, match="which no form solves for"):
            Model([mass], equations, [velocity_bc])


def test_boundary_condition_state_dependence_is_not_a_cycle():
    @equation(output="h_in")
    def inflow_thickness(*, h):
        return h

    model = Model([mass], [inflow_thickness], [thickness_bc])
    assert model.derived == ["h_in"]


def test_bad_boundary_name():
    for boundary in ["x", "y"]:
        with pytest.raises(ModelError, match="for both the boundary IDs and"):
            @boundary_condition(output="x", boundary=boundary)
            def f(*, y):
                return y


def test_bad_bounds():
    # `u` is derived in the first model and an input in the second
    for equations in ([velocity, surface], []):
        with pytest.raises(ModelError, match="which no form solves for"):
            Model([mass], equations, bounds=[LowerBound("u", 0.0)])

    with pytest.raises(ModelError, match="must be unique"):
        Model([mass], bounds=[LowerBound("h", 0.0), LowerBound("h", "b")])

    # The bound depends on the thickness, in the second case through the surface
    for value in ("h", "s"):
        with pytest.raises(ModelError, match="which the model solves for"):
            Model([mass], [velocity, surface], bounds=[LowerBound("h", value)])

    with pytest.raises(TypeError, match="number or variable name"):
        LowerBound("h", None)
