import pytest
import re
import numpy as np

from lagsim import Circuit, Gate, GateType


PARAM_TYPES = {GateType.XA, GateType.ZA, GateType.SA, GateType.CA}


@pytest.fixture
def circ():
    return Circuit(3, 5)




# Gate

def test_correct_gate():
    """generates a valid gate 
        and checks __repr__() provides the intended string"""
    gate = Gate(GateType.CA, 0, 1, 2)
    assert repr(gate) == "c_a(2, 0, 1)"

@pytest.mark.parametrize("gtype, args, kwargs, expected", [
    (GateType.H,  (0,),   {},         "h(0)"),
    (GateType.SA, (3,),   {"a": 2},   "s_a(2, 3)"),
    (GateType.ZA, (1,),   {"a": 4},   "z_a(4, 1)"),
    (GateType.XA, (1,),   {"a": 4},   "x_a(4, 1)"),
    (GateType.CA, (1, 2),  {"a": 2},  "c_a(2, 1, 2)"),
    (GateType.S,  (2,),   {},         "s(2)"),
    (GateType.Z,  (2,),   {},         "z(2)"),
    (GateType.X,  (2,),   {},         "x(2)"),
    (GateType.C,  (0, 1), {},         "c(0, 1)"),
    (GateType.M,  (5,),   {},         "m(5)"),
])
def test_repr_all_gate_types(gtype, args, kwargs, expected):
    """checks __repr__() for every gate type"""
    assert repr(Gate(gtype, *args, **kwargs)) == expected


def test_invalid_gtype():
    """try to create gate with invalid type"""
    with pytest.raises(ValueError, match="invalid gate type"):
        Gate(1337, 0)


def test_missing_param():
    """try to create parametrized gate w/o providing parameter"""
    with pytest.raises(ValueError, match="a must be provided"):
        Gate(GateType.SA, 0)


def test_excess_param():
    """try to generate a non-parametrized gate, providing a parameter """
    with pytest.raises(ValueError, match="a must be None"):
        Gate(GateType.H, 0, a=2)


@pytest.mark.parametrize("bad_a", [1.5, "1", True])
def test_invalid_param_type(bad_a):
    """try to generate a parametrized gate with a non-integer parameter"""
    with pytest.raises(TypeError, match="must be an integer"):
        Gate(GateType.SA, 0, a=bad_a)


def test_missing_index():
    """try to generate a two-qupit gate providing only one index"""
    with pytest.raises(ValueError, match="j must be provided"):
        Gate(GateType.C, 0)


def test_excess_index():
    """try generating a single-qupit gate, providing two indices"""
    with pytest.raises(ValueError, match="j must be None"):
        Gate(GateType.H, 0, j=1)


@pytest.mark.parametrize("bad_index", [1.5, "1", None, True, -1])
def test_invalid_index(bad_index):
    """tries to generate a gate acting on a non-integer / negative index"""
    with pytest.raises(ValueError, match="not a valid index"):
        Gate(GateType.H, bad_index)


@pytest.mark.parametrize("bad_index", [1.5, "1", True, -1])
def test_invalid_second_index(bad_index):
    """tries to generate a two-qupit gate with an invalid second index"""
    with pytest.raises(ValueError, match="not a valid index"):
        Gate(GateType.C, 0, bad_index)




# constructor

def test_init_valid(circ):
    """a freshly created circuit is empty and stores dim and p"""
    assert circ.dim == 3
    assert circ.p == 5
    assert circ.gates == []
    assert circ.num_m == 0
    assert len(circ) == 0


@pytest.mark.parametrize("bad_dim", [0, -1])
def test_init_invalid_dim(bad_dim):
    """number of qupits must be a positive integer"""
    with pytest.raises(ValueError, match="not a valid dimension"):
        Circuit(bad_dim, 3)


@pytest.mark.parametrize("bad_p", [1, 2, 4, 9, 15, 25, 49, -3])
def test_init_non_odd_prime(bad_p):
    """qupit dimension must be an odd prime"""
    with pytest.raises(ValueError, match="odd prime"):
        Circuit(2, bad_p)


@pytest.mark.parametrize("bad_p", [3.0, "3", True, None])
def test_init_non_integer_p(bad_p):
    """qupit dimension must be an integer"""
    with pytest.raises(TypeError, match="must be an integer"):
        Circuit(2, bad_p)


@pytest.mark.parametrize("p", [3, 5, 7, 11, 13])
def test_init_valid_primes(p):
    """odd primes are accepted"""
    assert Circuit(2, p).p == p


# addGate

def test_add_gate_appends_in_order(circ):
    """gates are stored in the order they are added"""
    circ.addGate(GateType.H, 0)
    circ.addGate(GateType.C, 0, 1)
    circ.addGate(GateType.SA, 2, a=3)

    assert len(circ) == 3
    assert [g.type for g in circ.gates] == [GateType.H, GateType.C, GateType.SA]
    assert (circ.gates[1].i, circ.gates[1].j) == (0, 1)
    assert circ.gates[2].a == 3


def test_add_gate_counts_measurements(circ):
    """only M gates increase num_m"""
    circ.addGate(GateType.H, 0)
    assert circ.num_m == 0
    circ.addGate(GateType.M, 0)
    circ.addGate(GateType.M, 1)
    assert circ.num_m == 2
    assert len(circ) == 3


@pytest.mark.parametrize("bad_i", [3, 10, -1])
def test_add_gate_index_out_of_range(circ, bad_i):
    """first index must be smaller than the number of qupits"""
    with pytest.raises(ValueError, match="not a valid index"):
        circ.addGate(GateType.H, bad_i)
    assert len(circ) == 0


@pytest.mark.parametrize("bad_j", [3, 10, -1])
def test_add_gate_second_index_out_of_range(circ, bad_j):
    """second index must be smaller than the number of qupits"""
    with pytest.raises(ValueError, match="not a valid index"):
        circ.addGate(GateType.C, 0, bad_j)
    assert len(circ) == 0


def test_add_gate_invalid_gate_not_stored(circ):
    """errors raised by Gate leave the circuit unchanged"""
    with pytest.raises(ValueError, match="a must be provided"):
        circ.addGate(GateType.SA, 0)
    with pytest.raises(ValueError, match="j must be provided"):
        circ.addGate(GateType.C, 0)
    assert len(circ) == 0
    assert circ.num_m == 0


# __repr__ / __str__

def test_repr(circ):
    """repr contains the constructor call and one line per gate"""
    circ.addGate(GateType.H, 0)
    circ.addGate(GateType.C, 0, 1)
    r = repr(circ)
    assert r.startswith("circ = Circuit(3, 5)\n")
    assert "circ.h(0)\n" in r
    assert "circ.c(0, 1)\n" in r
    assert r.index("circ.h(0)") < r.index("circ.c(0, 1)")


def test_str(circ):
    """str lists index, type, qupit indices and parameter of each gate"""
    circ.addGate(GateType.H, 0)
    circ.addGate(GateType.CA, 1, 2, 4)
    lines = str(circ).splitlines()
    assert lines[0] == "0: GateType.H 0 -> None (a: None)"
    assert lines[1] == "1: GateType.CA 1 -> 2 (a: 4)"


# random

def test_random_gate_counts():
    """number of gates and measurements matches the arguments"""
    rng = np.random.default_rng(0)
    c = Circuit.random(4, 10, 3, 5, terminal_measurement=False, rng=rng)
    assert len(c) == 10 + 3
    assert c.num_m == 3
    assert sum(g.type == GateType.M for g in c.gates) == 3


def test_random_terminal_measurement():
    """terminal_measurement appends one measurement per qupit"""
    rng = np.random.default_rng(1)
    n = 4
    c = Circuit.random(n, 10, 2, 5, terminal_measurement=True, rng=rng)
    assert len(c) == 10 + 2 + n
    assert c.num_m == 2 + n
    tail = c.gates[-n:]
    assert all(g.type == GateType.M for g in tail)
    assert sorted(g.i for g in tail) == list(range(n))


def test_random_few_gates_with_measurements():
    """edge case: measurements can be inserted into very short circuits"""
    c = Circuit.random(3, 1, 2, 3, terminal_measurement=False,
                       rng=np.random.default_rng(3))
    assert len(c) == 3
    assert c.num_m == 2


@pytest.mark.parametrize("seed", range(5))
def test_random_gates_valid(seed):
    """all gates have valid indices, and j != i for multi-qupit gates"""
    n, p = 4, 7
    c = Circuit.random(n, 50, 5, p, rng=np.random.default_rng(seed))
    for g in c.gates:
        assert 0 <= g.i < n
        if g.type.has_multi_index:
            assert 0 <= g.j < n
            assert g.j != g.i
        else:
            assert g.j is None


def test_random_without_params():
    """with_params=False only generates parameter-free gates"""
    c = Circuit.random(4, 50, 0, 5, terminal_measurement=False,
                       with_params=False, rng=np.random.default_rng(4))
    assert all(g.type not in PARAM_TYPES for g in c.gates)
    assert all(g.a is None for g in c.gates)


def test_random_with_params():
    """with_params=True only generates parameterized gates (plus H), a in [0, p)"""
    p = 5
    c = Circuit.random(4, 100, 0, p, terminal_measurement=False,
                       with_params=True, rng=np.random.default_rng(5))
    allowed = PARAM_TYPES | {GateType.H}
    for g in c.gates:
        assert g.type in allowed
        if g.type.has_param:
            assert 0 <= g.a < p
        else:
            assert g.a is None


def test_random_reproducible():
    """the same seed gives the same circuit"""
    c1 = Circuit.random(4, 20, 3, 5, rng=np.random.default_rng(42))
    c2 = Circuit.random(4, 20, 3, 5, rng=np.random.default_rng(42))
    assert repr(c1) == repr(c2)


@pytest.mark.parametrize("bad_n", [0, -1])
def test_random_invalid_n(bad_n):
    with pytest.raises(ValueError, match="not a valid dimension"):
        Circuit.random(bad_n, 1, 0, 3)


@pytest.mark.parametrize("bad_g", [-1, 1.5, "1", True])
def test_random_invalid_g(bad_g):
    with pytest.raises(ValueError, match="number of Clifford gates"):
        Circuit.random(3, bad_g, 0, 3)


@pytest.mark.parametrize("bad_m", [-1, 1.5, "1", True])
def test_random_invalid_m(bad_m):
    with pytest.raises(ValueError, match="number of measurement gates"):
        Circuit.random(3, 1, bad_m, 3)


def test_random_invalid_p():
    with pytest.raises(ValueError, match="odd prime"):
        Circuit.random(3, 1, 0, 4)
    with pytest.raises(TypeError, match="must be an integer"):
        Circuit.random(3, 1, 0, 3.0)