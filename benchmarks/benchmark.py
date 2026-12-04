import numpy as np

def bv(n, p, prt=False, return_s=False):
    """
    implements the Bernstein-Vazirani algorithm for a random pitstring of length n and qupit dimension p
    """

    from lagsim import Circuit, Gate, GateType
    import random as rnd

    # generate a random pitstring of length n
    s = [rnd.randrange(p) for _ in range(n)]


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

    if return_s:
        return circ, s
    else:
        return circ


def benchmark_n(p, start_n, step_n, stop_n, g, m, runs, frame_shots,
                do_sdim, do_cirq, do_aff, do_tableau, do_pauli,
                do_random, do_bv):

    from lagsim import Circuit
    from sdim import Program as SdimProgram
    import time
    import cirq

    times = []

    header = "n"  # header for csv file

    opti_time = sdim_time = cirq_time = cpm_time = tableau_time = frame_time = None

    #sdim simulation
    if do_sdim:
        header += ", single shot (sdim tableau)"

    #cirq simulation
    if do_cirq:
        header += ", single shot (cirq)"

    # tableau
    if do_tableau:
        header += f", single shot (tableau)"

    #frame simulation
    if do_pauli:
        header += f", additional {frame_shots} shots (Pauli frame)"

    if do_aff:
        header += f", {frame_shots} shots (affine frame)"

    for n in range(start_n, stop_n, step_n):

        # set times to 0 (for the methods which are conducted)

        #sdim simulation
        if do_sdim:
            sdim_time = 0   
        #cirq simulation
        if do_cirq:
            cirq_time = 0   
        if do_tableau:
            tableau_time = 0
        #frame simulation
        if do_pauli:
            frame_time = 0  
        if do_aff:
            cpm_time = 0    
        
        for run in range(runs):
            if run % 10 == 0:
                print(f"run {run} for n={n}")

            if do_random:
                circ = Circuit.random(n, g, m, p, terminal_measurement=False)
            elif do_bv:
                circ = bv(n, p)
                circ.removeParams()

            
            #sdim simulation
            if do_sdim:
                sdim_circ = circ.toSdim()
                sdim_program = SdimProgram(sdim_circ)
                start = time.time()
                sdim_program.simulate() 
                sdim_time += time.time() - start

            #cirq simulation
            if do_cirq:
                cirq_circ = circ.toCirq()
                cirq_sim = cirq.Simulator()
                start = time.time()
                cirq_sim.run(cirq_circ, repetitions=1)
                cirq_time += time.time() - start


            #tableau simulation
            if do_tableau:
                start = time.time()
                res_tableau = circ.runTableau()
                tableau_time += time.time() - start

            # Pauli frame simulation (needs tableau result)
            if do_pauli:
                start = time.time()
                circ.runPauli(frame_shots, res_tableau)
                frame_time += time.time() - start

            # affine frame simulation
            if do_aff:
                start = time.time()
                circ.runAff(frame_shots) 
                cpm_time += time.time() - start
 
        times.append([int(n)] + [t/runs for t in [sdim_time, cirq_time, tableau_time, frame_time, cpm_time] if t is not None])

    if do_random:
        np.savetxt(f"benchmarks/results/n_{start_n}-{stop_n}-{step_n}__p_{p}_g_{g}__m_{m}__c_{runs}.csv", np.array(times), delimiter=",", header=header)
    elif do_bv:
        np.savetxt(f"benchmarks/results/bv/n_{start_n}-{stop_n}-{step_n}__p_{p}_c_{runs}.csv", np.array(times), delimiter=",", header=header)

def benchmark_m():

    from lagsim import Circuit
    from sdim import Program as SdimProgram
    import time
    from collections import Counter
    import cirq
    from examples.bv import bv

    p = 3 # qupit dimension
    n = 4_000 # number of qupits
    
    g = 16_000  # Clifford gates 
    start_m = 200
    step_m = 200
    stop_m = 400
    #stop_m = 4_200
    m = 500 # measurement gates

    terminal_measurement = False

    do_sdim = False
    do_cirq = False
    do_cpm = True
    do_tableau = True
    do_frame = True

 
    do_bv = True


    runs = 20  # number of random circuits to generate
    frame_shots = 1_000
    


    times = []

    header = "n"  # header for csv file

    opti_time = sdim_time = cirq_time = cpm_time = tableau_time = frame_time = None

    
    #sdim simulation
    if do_sdim:
        header += ", single shot (sdim tableau)"

    #cirq simulation
    if do_cirq:
        header += ", single shot (cirq)"

    # tableau
    if do_tableau:
        header += f", single shot (tableau)"

    #frame simulation
    if do_frame:
        header += f", additional {frame_shots} shots (Pauli frame)"

    if do_cpm:
        header += f", {frame_shots} shots (CPM frame)"

    for n in range(start_m, stop_m, step_m):


        # set times 0 (for the methods which are conducted)


        #sdim simulation
        if do_sdim:
            sdim_time = 0   
        #cirq simulation
        if do_cirq:
            cirq_time = 0   
        if do_tableau:
            tableau_time = 0
        #frame simulation
        if do_frame:
            frame_time = 0  
        if do_cpm:
            cpm_time = 0    
        
        for run in range(runs):
            if run % 10 == 0:
                print(f"run {run} for n={n}")

            if random:
                circ = Circuit.random(n, g, m, p, terminal_measurement=False)
            elif do_bv:
                circ = bv(n, p)
                circ.removeParams()

            
            #sdim simulation
            if do_sdim:
                sdim_circ = circ.toSdim()
                sdim_program = SdimProgram(sdim_circ)
                start = time.time()
                sdim_program.simulate() 
                sdim_time += time.time() - start

            #cirq simulation
            if do_cirq:
                cirq_circ = circ.toCirq()
                cirq_sim = cirq.Simulator()
                start = time.time()
                cirq_sim.run(cirq_circ, repetitions=1)
                cirq_time += time.time() - start


            #tableau simulation
            if do_tableau:
                start = time.time()
                res_tableau = circ.runTableau()
                tableau_time += time.time() - start

            # Pauli frame simulation (needs tableau result)
            if do_frame:
                start = time.time()
                circ.runPauli(frame_shots, res_tableau)
                frame_time += time.time() - start

            # CPM frame simulation
            if do_frame:
                start = time.time()
                circ.runAff(frame_shots) 
                cpm_time += time.time() - start

            
        times.append([int(n)] + [t/runs for t in [sdim_time, cirq_time, tableau_time, frame_time, cpm_time] if t is not None])

    if do_random:
        np.savetxt(f"results/n_{start_m}-{stop_m}-{step_m}__g_{g}__m_{m}__c_{runs}.csv", np.array(times), delimiter=",", header=header)
    elif do_bv:
        np.savetxt(f"results/bv/n_{start_m}-{stop_m}-{step_m}__c_{runs}.csv", np.array(times), delimiter=",", header=header)