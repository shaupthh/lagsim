import pytest
import re
import numpy as np

from lagsim import Circuit, GateType



PRIMES = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71,
        73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157,
        163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239, 241,
        251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313, 317, 331, 337, 347, 349,
        353, 359, 367, 373, 379, 383, 389, 397, 401, 409, 419, 421, 431, 433, 439, 443, 449, 
        457, 461, 463, 467, 479, 487, 491, 499, 503, 509, 521, 523, 541, 547, 557, 563, 569,
        571, 577, 587, 593, 599, 601, 607, 613, 617, 619, 631, 641, 643, 647, 653, 659, 661,
        673, 677, 683, 691, 701, 709, 719, 727, 733, 739, 743, 751, 757, 761, 769, 773, 787,
        797, 809, 811, 821, 823, 827, 829, 839, 853, 857, 859, 863, 877, 881, 883, 887, 907, 
        911, 919, 929, 937, 941, 947, 953, 967, 971, 977, 983, 991, 997, 1009, 1013, 1019, 
        1021, 1031, 1033, 1039, 1049, 1051, 1061, 1063, 1069, 1087, 1091, 1093, 1097, 1103, 1109,
        1117, 1123, 1129, 1151, 1153, 1163, 1171, 1181, 1187, 1193, 1201, 1213, 1217, 1223, 1229, 
        1231, 1237, 1249, 1877, 2767, 4679, 7919]
        # all odd primes up to 1097 and some larger ones

# (un)comment to toogle fast testing (limited number of primes)
# PRIMES = PRIMES[:5]+[PRIMES[10]]+[PRIMES[20]]+[PRIMES[30]]



N = 10  # number of qupits for deterministic tests
NS = 400  # number of qupits for stochastic tests
TOL = 0.1 # tolerance for stochastic tests 
SHOTS = 10 # number of shots for frame simulators



##  generate circuits that can be executed with all backends

def circ_measure_initial(p):

    n = N
    circ = Circuit(10, p)
    for i in range(n):
        circ.m(i)
    return circ


def circ_x_a_gate(p):
    """
    creates circuit that peforms x-a-gates on every qupit
    """
    n = N
   

    circ = Circuit(10,  p = p)

    for i in range(n):
        circ.x_a(i, i % p)
        circ.m(i)

    return circ

def circ_h_measure(p):
    """
    applies a hadamard, followed by a measurement, to each qupit
    """

    n = NS
   

    circ = Circuit(n,  p = p)

    for i in range(n):
        circ.h(i)

        circ.m(i)

    return circ, None

def circ_h_z(p):
    """tranforms all qupits to X-basis, performs X-a gate, transforms back to Z-basis"""

    n = N
   

    circ = Circuit(n,  p = p)
    
    for i in range(n):

        # transform all qupits to |0:X> state
        circ.h(i)

        # apply Z(i%p)
        circ.z_a(i, i % p)

        # back to Z-basis: H^3
        circ.h(i)
        circ.h(i)
        circ.h(i)

        # measure
        circ.m(i)

    return circ

def circ_s(p):
    """
    generates a circuit that applies sequence of single-qupit gates including the S-gate 
    with deeterministic outcome to a single qupit
    """

    n = 1
   

    circ = Circuit(n,  p = p)

    circ.x(0)
    circ.h(0)
    circ.s(0)
    circ.h(0)
    circ.h(0)
    circ.h(0)
    circ.s(0)
    circ.h(0)
    circ.h(0)
    circ.h(0)

    circ.m(0)

    return circ

def circ_bell(p):
    """
    generates a cicuit which prepares two-qupit Bell paires
    """

    n = NS
   

    circ = Circuit(n,  p)

    for i in range(n // 2):
        circ.h(2*i)
        circ.c(2*i, 2*i+1)

        circ.m(2*i)
        circ.m(2*i+1)

    return circ, None

def circ_bv(p):
    """
    implements the Bernstein-Vazirani algorithm for a random pitstring of length n and qupit dimension p
    """
    rng = np.random.default_rng()
    n = NS

    # generate a random pitstring of length n
    s = [rng.integers(0, p) for _ in range(n)]


    circ = Circuit(n+1, p)
    circ.x(n)

    # apply H to all qupits
    for i in range(n+1):
        circ.h(i)

    # apply oracle
    for i in range(n):
        circ.c_a(i, n, a=s[i])

    # apply H to all qupits except the ancilla and measure
    for i in range(n):
        circ.h(i)
        circ.m(i)

    return circ, s




# circuits with deterministic results:
#  dictionary of circuit generating methods with function that returns expected result 
CIRCUITS = {
    "measure_initial": (circ_measure_initial, lambda p: [0] * N),
    "x_a_gate": (circ_x_a_gate, lambda p: [i % p for i in range(N)]),
    "h_z": (circ_h_z, lambda p: [i % p for i in range(N)]),
    "s": (circ_s, lambda p: [0]),
}

# circuits with stochastic results
STOCH_CIRCUITS = {
    "h_measure": (circ_h_measure, lambda p, res, _: all([
        # check that result is unformly random
        list(res).count(r)/NS == pytest.approx(1/p, abs=TOL) 
        for r in range(p)
        ])),
    "bell": (circ_bell, lambda p, res, _: all([
        # check that the two qupits in each bell pair are equal
        res[2*i] == res[2*i+1] for i in range(NS//2)
        ])),
    "bv": (circ_bv, lambda p, res, s: all([
        # check that the result is equal to the secret s
        res[i] == s[i] for i in range(len(s))
    ]))
}

##  fixtures

@pytest.fixture(params=PRIMES)
def prime(request):
    return request.param

@pytest.fixture(params=list(CIRCUITS))
def circuit(request, prime):
    make, expected = CIRCUITS[request.param]
    return make(prime), expected(prime)

@pytest.fixture(params=list(STOCH_CIRCUITS))
def circuit_stoch(request, prime):
    make, check = STOCH_CIRCUITS[request.param]
    circ, s = make(prime)
    return circ, check, s

## test all the circuits on different backends

# deterministic results

def test_tableau(circuit):
    circ, exp_result = circuit
    assert np.array_equal(circ.runTableau(), exp_result)
                          

def test_tableau_N(circuit):
    circ, exp_result = circuit
    assert np.array_equal(circ.runN(SHOTS), [exp_result] * SHOTS)

def test_affine(circuit):
    circ, exp_result = circuit
    assert np.array_equal(circ.runAff(SHOTS),  [exp_result] * SHOTS)

def test_pauli(circuit):
    circ, exp_result = circuit
    reference = circ.runTableau()
    assert np.array_equal(circ.runPauli(SHOTS, reference), [exp_result] * SHOTS)

# stochastic results

def test_tableau_stoch(circuit_stoch):
    rng = np.random.default_rng(0)
    circ, check, s = circuit_stoch
    res = circ.runTableau(rng)
    assert check(circ.p, res, s)

def test_tableau_N_stoch(circuit_stoch):
    rng = np.random.default_rng(0)
    circ, check, s = circuit_stoch
    res = circ.runN(SHOTS, rng)
    assert all([check(circ.p, r, s) for r in res]) 

def test_affine_stoch(circuit_stoch):
    rng = np.random.default_rng(0)
    circ, check, s = circuit_stoch
    res = circ.runAff(SHOTS, rng)
    assert all([check(circ.p, r, s) for r in res])

def test_pauli_stoch(circuit_stoch):
    rng = np.random.default_rng(0)
    circ, check, s = circuit_stoch
    reference = circ.runTableau(rng)
    res = circ.runPauli(SHOTS, reference, rng)
    assert all([check(circ.p, r, s) for r in res])