# %%
import math

import pytest
import re
import numpy as np
from lagsim import TableauSim

PVALS = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71,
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

@pytest.fixture(params=PVALS)
def sim_obj(request):
    """
    returns TableauSim object with dim = 10
    to be used for small deterministic tests
    """
    return TableauSim(p=request.param, dim=30)

@pytest.fixture(params=PVALS)
def sim_obj_stoch(request):
    """
    returns TableauSim object for stochastic tests
    """
    return TableauSim(p=request.param, dim=200)




#### basic object functionality

def test_repr(sim_obj):
    """
    test that __repr__ returns the correct string
    """
    string = f"TableauSim(dim={sim_obj.dim}, p={sim_obj.p})\n" + \
        "Tableau:\n" + str(sim_obj.tableau) + "\nDestabiliser tableau:\n" + str(sim_obj.destab_tableau)
    assert sim_obj.__repr__() == string

@pytest.mark.parametrize("p, exc, message", [
    pytest.param(0.2, TypeError, r"qupit dimension must be an integer"),
    pytest.param(2, ValueError, r"qupit dimension must be an odd prime, 2 given" ),
    pytest.param(15, ValueError, r"qupit dimension must be an odd prime, 15 given" )
])
def test_dim(p, exc, message):
    """tests that p which is not an integer, 2 or not prime is rejected"""
    with pytest.raises(exc, match=message):
        sim = TableauSim(1, p)

@pytest.mark.parametrize("dim", [0.2, -1, 0])
def test_p(dim):
    """tests that dim which is not a positive integer is rejected"""
    with pytest.raises(ValueError, match=re.escape(f"{dim} is not a valid dimension")):
        sim = TableauSim(dim, 3)

@pytest.mark.parametrize("i", [0.2, -1, 30])
def test_invalid_index(sim_obj, i):
    """
    tests that an invalid index for the given dimension is rejected
    """
    with pytest.raises(ValueError, match=f"{i} is not a valid index for dimension {sim_obj.dim}"):
        sim_obj.h(i)




### simulation

def test_measure_initial(sim_obj):
    """
    measure all qupits in intial state (|0>)
    """
    for i in range(sim_obj.dim):
        assert sim_obj.measure(i) == 0

def test_x_gate(sim_obj):
    """
    define single 
    """
    for i in range(sim_obj.dim):
        sim_obj.x_a(i % sim_obj.p, i)
    for i in range(sim_obj.dim):
        assert sim_obj.measure(i) == i % sim_obj.p

def test_h_measure(sim_obj_stoch):
    """
    test that Hadamard gate followed by measurement results in uniform distribution
    """
    res = []
    rng = np.random.default_rng(0)   # fixing rng seed to ensure reproducibility

    for i in range(sim_obj_stoch.dim):
        sim_obj_stoch.h(i)
        res.append(sim_obj_stoch.measure(i, rng=rng))
    tol = 0.1
    for r in set(res):
        assert res.count(r)/sim_obj_stoch.dim == pytest.approx(1/sim_obj_stoch.p, abs=tol)   

def test_h_z(sim_obj):

    
    for i in range(sim_obj.dim):

        # transform all qupits to |0:X> state
        sim_obj.h(i)

        # apply Z(i%p)
        sim_obj.z_a(i % sim_obj.p, i)

        # back to Z-basis: H^3
        sim_obj.h(i)
        sim_obj.h(i)
        sim_obj.h(i)

        assert sim_obj.measure(i) == i % sim_obj.p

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

    assert sim_obj.measure(0) == 0    


def test_bell(sim_obj):
    """
    prepares two-qupit bell paires
    """

    for i in range(sim_obj.dim // 2):
        sim_obj.h(2*i)
        sim_obj.c(2*i, 2*i+1)

        a = sim_obj.measure(2*i)
        assert a == sim_obj.measure(2*i+1)

def test_teleport(sim_obj):
    """
    for each tripple of qupits, peforms a quantum teleportation of the state of the first qupit 
    to the last qupit
    generates a random state, checks by inverting state preparation on output qupit
    """
    rng = np.random.default_rng(0)


    for i in range(sim_obj.dim // 3):

        rnd_a, rnd_b, rnd_c = rng.integers(low=0, high=sim_obj.p, size=3)  # random values for state prep
        
        # prepare first qupit of each triple in random state param by rnd_a,rnd_b,rnd_c
        sim_obj.z_a(rnd_a, 3*i)
        sim_obj.h(3*i)
        sim_obj.x_a(rnd_b, 3*i)
        sim_obj.s_a(rnd_c, 3* i)
        # sim_obj.x_a(sim_obj.p-1, 3*i)

        # perform quantum teleportation
        
        #prepare Bell state
        sim_obj.h(3*i+1)
        sim_obj.c(3*i+1, 3*i+2)

        # Alice ####
        sim_obj.c(3*i,3*i+1)
        sim_obj.h(3*i)
        a = sim_obj.measure(3*i) 
        b = sim_obj.measure(3*i+1) 
        # assert a // sim_obj.p == 0
        # assert b // sim_obj.p == 0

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
        # sim_obj.x_a(-(sim_obj.p-1), 3*i+2)

        assert sim_obj.measure(3*i+2) == 0




