import math

import pytest
import re
import numpy as np
from lagsim import AffFrame 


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

@pytest.fixture(params=PRIMES)
def sim_obj(request):
    """
    returns TableauSim object with dim = 10
    to be used for small deterministic tests
    """
    rng = np.random.default_rng(0)

    return AffFrame(p=request.param, n=30, shots=100, rng=rng)

@pytest.fixture(params=PRIMES)
def sim_obj_stoch(request):
    """
    returns TableauSim object for stochastic tests
    """
    rng = np.random.default_rng(0)

    return AffFrame(p=request.param, n=30, shots=200, rng=rng)



#### basic object functionality

@pytest.mark.parametrize("p", PRIMES)
def test_repr(p):
    """
    test that __repr__ returns the correct string
    """

    p = 3
    n = 5
    rng = np.random.default_rng(0)

    sim_obj = AffFrame(p=p, n=n, shots=n, rng=rng)

    string = f"AffFrame(p={sim_obj.p}, n={sim_obj.n})\n" + \
        "Tableau:\n" + str(sim_obj.tableau)
    assert sim_obj.__repr__() == string


@pytest.mark.parametrize("p, exc, message", [
    pytest.param(0.2, TypeError, r"qupit dimension must be an integer"),
    pytest.param(2, ValueError, r"qupit dimension must be an odd prime, 2 given" ),
    pytest.param(15, ValueError, r"qupit dimension must be an odd prime, 15 given" )
])
def test_p(p, exc, message):
    """tests that p which is not an integer, 2 or not prime is rejected"""
    with pytest.raises(exc, match=message):
        sim = AffFrame(p, 1, 10)

@pytest.mark.parametrize("n", [0.2, -1, 0])
def test_n(n):
    """tests that dim which is not a positive integer is rejected"""
    with pytest.raises(ValueError, match=f"{n} is not a valid dimension"):
        sim = AffFrame(3, n, 10)

@pytest.mark.parametrize("i", [0.2, -1, 30])
def test_invalid_index(sim_obj, i):
    """
    tests that an invalid index for the given dimension is rejected
    """
    with pytest.raises(ValueError, match=re.escape(f"{i} is not a valid index for dimension {sim_obj.n}")):
        sim_obj.h(i)

### simulation

def test_measure_initial(sim_obj):
    """
    measure all qupits in intial state (|0>)
    """
    for i in range(sim_obj.n):
        assert np.array_equal(sim_obj.m(i), [0] * sim_obj.shots)

def test_x_gate(sim_obj):
    """
    define single 
    """
    for i in range(sim_obj.n):
        sim_obj.x_a(i % sim_obj.p, i)
    for i in range(sim_obj.n):
        assert np.array_equal(sim_obj.m(i), [i % sim_obj.p] * sim_obj.shots)

def test_h_measure(sim_obj_stoch):
    """
    test that Hadamard gate followed by measurement results in uniform distribution
    """
    res = []
    rng = np.random.default_rng(0)   # fixing rng seed to ensure reproducibility

    for i in range(sim_obj_stoch.n):
        sim_obj_stoch.h(i)
        res += list(sim_obj_stoch.m(i, rng=rng))
    tol = 0.1
    for r in set(res):
        assert res.count(r)/len(res)  == pytest.approx(1/sim_obj_stoch.p, abs=tol)   

def test_h_z(sim_obj):

    
    for i in range(sim_obj.n):

        # transform all qupits to |0:X> state
        sim_obj.h(i)

        # apply Z(i%p)
        sim_obj.z_a(i % sim_obj.p, i)

        # back to Z-basis: H^3
        sim_obj.h(i)
        sim_obj.h(i)
        sim_obj.h(i)

        assert np.array_equal(sim_obj.m(i), [i % sim_obj.p] * sim_obj.shots)


def test_s(sim_obj):
    """
    runs a sequence of single-qupit gates including the S-gate 
    with deeterministic outcome
    """
    sim_obj.x(0)
    sim_obj.h(0)
    sim_obj.s(0)
    sim_obj.h(0)
    sim_obj.h(0)
    sim_obj.h(0)
    sim_obj.s(0)
    sim_obj.h(0)
    sim_obj.h(0)
    sim_obj.h(0)

    assert np.array_equal(sim_obj.m(0),  [0] * sim_obj.shots)    

def test_bell(sim_obj):
    """
    prepares two-qupit bell paires
    """

    for i in range(sim_obj.n // 2):
        sim_obj.h(2*i)
        sim_obj.c(2*i, 2*i+1)

        a = sim_obj.m(2*i)
        assert np.array_equal(a, sim_obj.m(2*i+1))

def test_teleport(sim_obj):
    """
    for each tripple of qupits, peforms a quantum teleportation of the state of the first qupit 
    to the last qupit
    generates a random state, checks by inverting state preparation on output qupit
    """ 
    rng = np.random.default_rng()   


    for i in range(sim_obj.n // 3):

        rnd_a = np.array(rng.integers(low=0, high=sim_obj.p, size=sim_obj.shots))
        rnd_b = np.array(rng.integers(low=0, high=sim_obj.p, size=sim_obj.shots))
        rnd_c = np.array(rng.integers(low=0, high=sim_obj.p, size=sim_obj.shots))  # random values for state prep
        
        # prepare first qupit .of each triple in random state param by rnd_a,rnd_b,rnd_c
        sim_obj.z_a(rnd_a, 3*i)
        sim_obj.h(3*i)
        sim_obj.x_a(rnd_b, 3*i)
        sim_obj.s_a(rnd_c, 3* i)


    # perform quantum teleportation
        
        #prepare Bell state
        sim_obj.h(3*i+1)
        sim_obj.c(3*i+1, 3*i+2)


        # Alice ####
        sim_obj.c(3*i,3*i+1)
        sim_obj.h(3*i)
        a = sim_obj.m(3*i) 
        b = sim_obj.m(3*i+1) 


        # Bob #### 
        sim_obj.h(3*i+2)
        sim_obj.h(3*i+2)


        # apply classical control
        sim_obj.x_a(b, 3*i+2)  
        sim_obj.z_a(-a, 3*i+2) 


        # invert state preperation on Bob's qutrit
        sim_obj.s_a(-rnd_c, 3*i+2)
        sim_obj.x_a(-rnd_b, 3*i+2)
        sim_obj.h(3*i+2)
        sim_obj.h(3*i+2)
        sim_obj.h(3*i+2)
        sim_obj.z_a(-rnd_a, 3*i+2)

        assert np.array_equal(sim_obj.m(3*i+2),  [0] * sim_obj.shots)
