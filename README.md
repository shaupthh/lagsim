# lagsim


An efficient simulator for stabilizer (Clifford) circuits on qupits of prime dimension p based on the Lagrangian formalism.


## Features

- 'Affine frame' simulation: simulation of n-qupit stabilizer circuits in O(n) time
- Stabilizer tableau-based simulation: for reference, lagsim also implements a simulator backend based on the stabilizer tableau formalism. This method is also used for qubits in [Stim](https://github.com/quantumlib/stim) and for general qudits in [sdim](https://github.com/events555/sdim)
- Pauli frame simulation: this method, introduced for qubits in Stim, and also implemented for qudits in sdim, allows to compute additional samples from the circuit efficiently, when a reference sample is given. 
- Circuit class to construct stabilizer circuits explicitly or randomly. This class can be used as a 'frontend' to run circuits on the  different 'backends' (affine frame, stabilizer tableau, Pauli frame).
- Export circuits to [Cirq](https://quantumai.google/cirq) and [sdim](https://github.com/events555/sdim) format


## Installation

Requires Python 3.11 or newer and numpy 2.2.6 or newer.

```bash
pip install lagsim
```

Optional features:

```bash
pip install "lagsim[cirq]"   # For circuit export to Cirq format
pip install "lagsim[sdim]"   # For circuit export to sdim format
pip install "lagsim[all]"    # everything, including dev and plotting tools
```

### From source (development)

```bash
git clone https://github.com/shaupthh/lagsim
cd lagsim
pip install -e ".[dev]"
```

## Quick start

```python
from lagsim import Circuit

# Create a qutrit circuit that creates a Bell pair and measures both qutrits
circ = Circuit(dim=2, p=3)            # create a circuit with 2 (dim=2) qutrits (p=3)

circ.h(0)                             #  Hadamard gate on first qupit
circ.c(0, 1)                          # CNOT gate with first qupit as source, second qupit as target
circ.m(0)                             # measure first qupit
circ.m(1)                             # measure second qupit

# run circuit using the Affine Frame simulator, creating 100 samples
results = circ.runAff(100)      # results is a 100 x 2 dimensional numpy array


# alternatively, a combination of the stabilizer tableau and the Pauli frame simulator can be used

# compute reference results. For large circuits, this is the bottleneck, as the runtime of the tableau simulator scales as O(n^2).
ref_results = circ.runTableau()       # ref_results is a 2 dimensional numpy array

# compute 100 samples with the Pauli frame method, using the reference computed with the stabilizer tableau method as a seed.
res_pauli = circ.runPauli(100, ref_results) # res_pauli is a 100 x 2 dimensional numpy array
```

Currently, the Circuit class does not support measurement results as control parameters for subsequent classically controlled gates. Such circuits can, however, be simulated directly with the affine frame simulator:  

```python
from lagsim import AffFrame

p = 7

sim = AffFrame(p, 3, 1)  

# Input state

sim.x_a(1, 0)
sim.h(0)
sim.h(0)
sim.h(0)


#prepare Bell state
sim.h(1)
sim.c(1, 2)

# Alice ####
sim.c(0,1)
sim.h(0)
a = sim.m(0) 
b = sim.m(1) 

# Bob #### 
sim.h(2)
sim.h(2)

# apply classical control
sim.x_a(b, 2)  
sim.z_a(-a, 2) 


# undo state preparation
sim.h(2)
sim.x_a(-1, 2)

# measure 
results =  sim.m(2) 

print(results)  # [0]
```

## Examples

Runnable scripts are in [`examples/`](examples/):

| Script | Description |
| --- | --- |
| `bv.py` | Bernstein-Vazirani algorithm |
| `deep_circ.py` | generating and simulating  deep random circuits |
| `teleportation.py` | simulates the quantum teleportation protocol using the affine frame simulator |

```bash
python3 examples/bv.py
```

## Affine frame algorithm - conceptual background
The established method for the simulation of quantum stabilizer circuit is the stabiliser tableau method, implemented for qubits in  [Stim](https://github.com/quantumlib/stim) and for qudits in [sdim](https://github.com/events555/sdim). The asymptotic runtime complexity of the stabilizer tableau algorithm is roughly $O(n+g*n+m*n^2)$, where n is the number of qubits / qudits, g is the number of (Clifford) gates and m is the number of measurements. 
In addition to the affine frame simulator (see below) lagsim also comes with a highly vectorized implementation of the stabilizer tableau simulator. This has been used to benchmark the affine frame simulator against, but it might also be useful on its own, e.g. for simulation of non-Clifford circuits by stabilizer decomposition.

For qubits, the stabilizer tableau is a binary matrix (matrix over $F_2$), together with phase information. For odd-prime qudits (qupits), the tableau can be interpreted as an affine Lagrangian subspace over $F_p$, where the phase information corresponds to the affine part.

For the case of odd prime, the affine frame algorithm that lagsim uses, is asymptotically much faster. Unlike for qubits, there is no need to track the complete quantum state through the stabilizer circuit. Instead, it suffices to track a single sample from the affine Lagrangian subspace representing the initial state. This is possible because - unlike the qubit stabilizer fragment - the odd-prime dimensional stabilizer fragment is non-contextual.

 As a consequence, operations corresponding to the gates in the circuit only need to be performed on the given sample. Clifford gates correspond to affine symplectic maps on $F_p^{2n}$, which only need to be calculated on single points in the affine frame algorithm, so the complexity of each gate is constant in the number of qupits.

The best way to understand how measurements work in this framework is to use a view related to Categorical Quantum Mechanics. The odd-prime dimensional stabilizer fragment allows for a particularly nice categorical representation. This presentation, which was developed by Robert Booth, Cole Comfort and Titouan Carette, represents stabilizer circuits as morphisms in a category of affine Lagrangian relations over $F_p$.  Measurements are captured by a the CPM construction. Crucially, this relation describing measurement is local: it only acts on two coordinates of the phase-space point, independent of the number of qupits in the circuit.

 This results in a simulation algorithm that runs in $O(n+g+m)$ time overall.

## Project structure

```
src/lagsim/     package source
examples/       simple example circuits
tests/          test suite
benchmarks/     benchmark scripts, including some results and plots comparing lagsim with Cirq and sdim
```



## License

Distributed under the BSD 3 license. See [`LICENSE`](LICENSE).
