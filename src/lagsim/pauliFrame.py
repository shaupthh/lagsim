"""
@author: Sascha Haupt
"""

import numpy as np
from typing import List
from .circuit import GateType, Gate
from .utils import isDim, assureOddPrime, assureValidIndex

class PauliFrame:  

    def __init__(self, p: int, n: int, shots: int, reference_results: List[int], rng=None) -> None:

        isDim(n)
        isDim(shots)
        assureOddPrime(p)

        self.p : int = p                        # qupit dimension
        self.n : int = n                        # number of qupits
        self.shots : int = shots                # number of shots
        self.reference_results : List[int] = reference_results  # reference measurement results (from tableau simulation)

        rng = rng or np.random.default_rng()

        self.measurement_index: int = 0 # index to keep track of meausurements

        # determine datatype and min / max values for samples
        for dtype in (np.int8, np.int16, np.int32, np.int64):

            # save min / max, such that x+-p*x can still be computed without overflow
            self.max_value = np.iinfo(dtype).max // (p + 1)
            self.min_value = int(np.ceil(np.iinfo(dtype).min / (p + 1)))

            if self.p <= self.max_value and -self.p >= self.min_value:
               self.datatype = dtype
               break
        else:       # loop completed without break
            raise ValueError("qupit dimension too high")


        # initilaize tableau: zblock: random, xblock: zeros
        z_block = rng.integers(0, self.p, size=(self.n, self.shots), dtype=self.datatype)
        x_block = np.zeros((self.n, self.shots), dtype=self.datatype)
        self.tableau = np.vstack((z_block, x_block))

    def lazy_modulo(self, i: int):
        """
        performs modulo on column i if data in that column exceeds range that can
        safely be handled by self.datatype
        """
        zrow = self.tableau[i, :]
        xrow = self.tableau[self.n+i, :] 

        if zrow.max() > self.max_value or zrow.min() < self.min_value:
            zrow %= self.p

        if xrow.max() > self.max_value or xrow.min() < self.min_value:
            xrow %= self.p

    def apply_gate(self, gate: Gate, rng=None) -> np.ndarray | None:
        """
        Parameters
        ----------
        gate : Gate
            gate to apply

        Returns
        -------
        np.array | None
            array of measurement results if gate is measurement, else None
        """

        rng = rng or np.random.default_rng()

        i : int = gate.i
        j : int = gate.j

        self.lazy_modulo(i)
        if j is not None:
            self.lazy_modulo(j)

        match(gate.type):
            # Pauli gates have no effect on the Pauli frame
            case GateType.X:
                pass 
            case GateType.Z:
                pass
            case GateType.XA:
                pass
            case GateType.ZA:
                pass
            case GateType.H:
                # set colum x_i to -z_i and z_i to x_i
                tableau_z_i = self.tableau[i, :].copy()
                self.tableau[i, :] = self.tableau[self.n+i, :]
                self.tableau[self.n+i, :] = -tableau_z_i
            case GateType.S:
                # set column z_i to z_i + x_i
                self.tableau[i, :] += self.tableau[self.n+i, :]
            case GateType.C:
                #set column z_i to z_i - z_j
                # and        x_j to x_j + x_i
                if j is None:
                    raise AssertionError("j must be set for CNOT gate")
                self.tableau[i, :] -= self.tableau[j, :]
                self.tableau[self.n+j, :] += self.tableau[self.n+i, :]
            case GateType.SA:
                # set column z_i to z_i + a* x_i
                self.tableau[i, :] += gate.a * self.tableau[self.n+i, :]
            case GateType.CA:
                #set column z_i to z_i - z_j
                # and        x_j to x_j + x_i
                if j is None:
                    raise AssertionError("j must be set for CNOT gate")
                self.tableau[i, :] -= gate.a * self.tableau[j, :]
                self.tableau[self.n+j, :] += gate.a * self.tableau[self.n+i, :]
            case GateType.M:
                return self.measure(i, rng)
            case _:
                raise NotImplementedError(f"Gate type: {gate.type} not implemented for Pauli frame simulation")
            
    
            
    def measure(self, i: int, rng=None) -> None:
        """
        performs measurement of ith qupit in Z basis
        

        Parameters
        ----------
        i : int
            qupit index

        Returns
        -------
        None
        """

        rng = rng or np.random.default_rng()

        assureValidIndex(i, self.n)

        # measurement result: refernce + x_i
        result: int = (self.reference_results[self.measurement_index] + self.tableau[i+self.n, :]) % self.p

        #collapse Frame
        self.tableau[i, :] = rng.integers(0, self.p, size=(self.shots,), dtype=int)

        self.measurement_index += 1

        return result



                
