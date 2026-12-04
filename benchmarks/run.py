import sys
import os
from benchmark import benchmark_n

if __name__ == "__main__":


    ## benchmark against cirq for n = 5...15

    p = 3 # qupit dimension
    start_n = 5 # number of qupits
    step_n = 1
    stop_n = 16
    runs = 20  # number of random circuits to generate
    frame_shots = 1_000

    g = 80  # Clifford gates 
    m = 5  # measurement gates

    do_sdim = False
    do_cirq = True
    do_aff = True
    do_tableau = True
    do_pauli = True

    do_random = False
    do_bv = True


    benchmark_n(p, start_n, step_n, stop_n, g, m, runs, frame_shots,
                do_sdim, do_cirq, do_aff, do_tableau, do_pauli,
                do_random, do_bv)

    do_random = True
    do_bv = False

    benchmark_n(p, start_n, step_n, stop_n, g, m, runs, frame_shots,
            do_sdim, do_cirq, do_aff, do_tableau, do_pauli,
            do_random, do_bv)


    ## benchmark against sdim for n = 50 ... 500

    do_cirq = False
    do_sdim = True

    start_n = 50 # number of qupits
    step_n = 10
    stop_n = 510

    g = 2_000  # Clifford gates 
    m = 50  # measurement gates
    runs = 20  # number of random circuits to generate
    frame_shots = 1_000

    benchmark_n(p, start_n, step_n, stop_n, g, m, runs, frame_shots,
            do_sdim, do_cirq, do_aff, do_tableau, do_pauli,
            do_random, do_bv)

    do_random = False
    do_bv = True

    benchmark_n(p, start_n, step_n, stop_n, g, m, runs, frame_shots,
        do_sdim, do_cirq, do_aff, do_tableau, do_pauli,
        do_random, do_bv)