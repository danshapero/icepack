import pytest
from icepack.models import Model, equation, variational_form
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


def test_unused_equations():
    @equation(output="c")
    def f(*, b):
        return None

    @equation(output="d")
    def g(*, c):
        return None

    # `f` only feeds into `g`, which no form uses, so both are unused
    with pytest.raises(ModelError, match=r"\['f', 'g'\] are not used"):
        Model([mass], [velocity, surface, f, g])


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
