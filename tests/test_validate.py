import pytest
from enum import Enum, auto
from lagsim import GateType, Circuit

PRIMES = [3, 5, 7] # , 11, 13]

PARALLEL = True

N = 16  # number of qupits
NC = 8 # number of qupits for test against cirq
G = 40  # Clifford gates
M = 3   #measurement gates

CIRCS = 120  # number of random circuits to generate for each test

class Reference(Enum):
    # reference method

    SDIM = auto()
    CIRQ = auto()

class Backend(Enum):
    # lagsim backend

    TABLEAU = auto()
    PAULI = auto()
    AFFINE = auto()


def run_cirq(circ, shots):
    import cirq 
    import time
    from collections import Counter



    cirq_circ = circ.toCirq()
    cirq_sim = cirq.Simulator()
    start = time.time()
    cirq_results = cirq_sim.run(cirq_circ, repetitions=shots)
    cirq_time = time.time() - start

    # rearrange cirq results
    cirq_reslist = [v for k, v in sorted(cirq_results.records.items(), key=lambda x: int(x[0]))]
    rearranged_results = [[] for shot in range(shots)]
    for shot in range(shots):
        for i in range(len(cirq_results.records)):
            rearranged_results[shot].append(int(cirq_reslist[i][shot][0][0]))
        rearranged_results[shot] = tuple(rearranged_results[shot])

    rearranged_results.sort()
    counter_cirq = Counter(tuple(r) for r in rearranged_results)
    values_cirq = set(counter_cirq.keys())
                      
    return values_cirq, counter_cirq, rearranged_results, cirq_time

def _run_circuit(n: int, p: int, g: int, m: int, shots: int, terminal_measurement: bool, reference: Reference,
                  backend: Backend, i: int):
    """helper method for parrelisation
    creates a circuit with n qupits, g clifford gates, m measurements
    if terminal_measurement is true, measure each qupit at the end (in addition to the m measurements)
    returns: ()
    """

   

    circ = Circuit.random(n, g, m, p, terminal_measurement=terminal_measurement) 
    return circ, run_given_circuit(circ, shots, reference, backend, i)  

def run_given_circuit(circ, shots, reference: Reference, backend: Backend, i: int = 0):

    from sdim import Program as SdimProgram
    from collections import Counter
    from itertools import chain

    if i % 6 == 0:
        print(f"starting simulation of circuit {i}")


    res = []
    res_ref = []

    # while True:
        
    if reference == Reference.SDIM:    
        # compute reference by sdim

        sdim_circ = circ.toSdim()
        sdim_program = SdimProgram(sdim_circ)
        res_sdim = redorder_sdim_results(circ, [sdim_program.simulate() for _ in range(shots)])
        res_ref =  [[int(res.measurement_value)  for res in results] for results in res_sdim]
            
    elif reference == Reference.CIRQ:
        # compute reference by cirq 

        _, _, res_cirq_add, cirq_time_add = run_cirq(circ, shots)
        res_ref = res_cirq_add

    else: raise ValueError(f"Reference {reference} not supported")

        
    counter_ref = Counter(tuple(r) for r in res_ref)
    values_ref = set(counter_ref.keys())

    if backend == Backend.AFFINE:
        res = list(circ.runAff(shots))
        
    elif backend == Backend.TABLEAU:
        res = list(circ.runN(shots))

    elif backend == Backend.PAULI:
        # first compute reference (seed) result by tableau
        res_tableau = list(circ.runTableau())

        res = list(circ.runPauli(shots, res_tableau[0]))

    else:
        raise ValueError(f"Backend {backend} not supported")


    counter = Counter(tuple(r) for r in res)
    values = set(counter.keys())

    if not values == values_ref:
        print(f"circuit {i} failed: values {values} != reference values {values_ref}")
        return True
    else:
        return False

    


def run(p: int, n: int, no_circs: int, shots: int, g: int, m: int, terminal_measurement: bool, 
        parallel: bool, reference: Reference, backend: Backend):
    from functools import partial
    from multiprocessing import Pool as MpPool
    

    succesful_circuits = []
    failed_circuits = []
    tableau_failed_circuits = []

    print("****************")
    print (f"running {no_circs} circuits, {shots} shots each, with p={p}, n={n}, \
           using {backend} backend against {reference}...")
   

    run_wrapper = partial(_run_circuit, n, p, g, m, shots, terminal_measurement, reference, backend)

    if parallel:
        
        with MpPool() as pool:
            results = pool.map(run_wrapper, range(no_circs))
            circs, failed = zip(*results)
            for i, circ in enumerate(circs):
                if failed[i]:
                    failed_circuits.append(circ)
                else:
                    succesful_circuits.append(circ)

    else:
        for i in range(no_circs):
            circ, failed = run_wrapper(i)
            if failed:
                failed_circuits.append(circ)
            else:
                succesful_circuits.append(circ)

    print(f"Number of succesful circuits: {len(succesful_circuits)} of {no_circs}")
    return(succesful_circuits, failed_circuits, tableau_failed_circuits)


def redorder_sdim_results(circ, results):
    """ 
    put sdim results in the order the measuremnts apear in the cicuit object
    """
    reordered_results = []
    for res in results:
        reordered_res = []
        # put results in stacks according to qupit index
        stacks = [[] for _ in range(circ.dim)]
        for single_res in res:
            stacks[single_res.qudit_index].append(single_res)

        for gate in circ.gates:
            if gate.type == GateType.M:
               reordered_res.append(stacks[gate.i].pop(0)) 
        reordered_results.append(reordered_res)

    return reordered_results
    
def profile():
    n = 100
    g = 1_000
    m = 20
    p = 3

    no_circs = 50
    shots = 100


    import cProfile
    import pstats

    with cProfile.Profile() as profile:
        for run in range(runs):
            circ = Circuit.random(n, g, m, p, terminal_measurement=False)
            res = circ.runAff(shots)
   
    stats = pstats.Stats(profile)
    project_dir = "/home/sascha/projects/lagsim/"

    # Keep only files from project dir
    stats.stats = {k: v for k, v in stats.stats.items() 
                   if project_dir in k[0]}
    stats.strip_dirs()
    stats.sort_stats('cumtime')
    stats.print_stats()


@pytest.mark.parametrize("p", PRIMES)
@pytest.mark.parametrize("backend", [Backend.TABLEAU, Backend.AFFINE, Backend.PAULI])
def test_validate_sdim(p, backend):

    n = N

    terminal_measurement = False

    parallel = PARALLEL

    reference = Reference.SDIM

    no_circs = CIRCS  # 50 # number of random circuits to generate

    g = G # Clifford gates 
    m = M # measurement gates
    
    shots = p**m * 100


    
    assert run(p, n, no_circs, shots, g, m, terminal_measurement, parallel, reference, backend)

# validation against cirq (only for p=3)
@pytest.mark.parametrize("backend", [Backend.TABLEAU, Backend.AFFINE, Backend.PAULI])
def test_validate_cirq(backend):

    n = NC
    p = 3

    terminal_measurement = False

    parallel = PARALLEL

    reference = Reference.CIRQ

    no_circs = CIRCS  # 50 # number of random circuits to generate

    g = G # Clifford gates 
    m = M # measurement gates
    
    shots = p**m * 100


    
    assert run(p, n, no_circs, shots, g, m, terminal_measurement, parallel, reference, backend)