# -*- coding: utf-8 -*-
"""
@author: Sascha Haupt

"""

from enum import Enum, auto
from typing import List, Self
import numpy as np

from .utils import isDim, assureValidIndex, assureOddPrime, isInteger


class GateType(Enum):

    # values are only used to distiguish gate types, generate them automatically

    # quantum
    H = auto()   # Hadamard                                                                            PARAMS:  i
    SA = auto()  # phase gate parameterized by a                                                       PARAMS: a, i
    CA = auto()  # CNOT paramterized by a                                                              PARAMS: a, i, j
    ZA = auto()  # Pauli Z parameterized by a                                                          PARAMS: a, i
    XA = auto()  # Pauli X parameterized by a                                                          PARAMS: a, i
    Z = auto()   # = ZA for a= 1
    X = auto()   # = XA for a= 1
    S = auto()   # = SA for a = 1
    C = auto()   # = CA for a = 1

    M = auto()   # computational basis (Z) measurement on qupit i
      
    @property
    def quantum(self):
        return  True # not (self.quantum_class or self.classical)
        # only quantum gates are implemented in this version

    @property
    def has_param(self):
        return self in {GateType.SA, GateType.CA, GateType.ZA, GateType.XA}
    
    @property
    def has_multi_index(self):  
        return self in {GateType.C, GateType.CA}


class Gate:


    def __init__(self, gtype: GateType, i: int, j: int|None = None,
                  a: int|None = None):

        if not isinstance(gtype, GateType):
            raise ValueError("invalid gate type") 
        self.type: GateType = gtype

        # first qupit index
        assureValidIndex(i)
        self.i: int = i  


        # parameter - only applies for parameterized gates
        if gtype.has_param:
            if a is None:
                raise ValueError(f"a must be provided for parameterized gate")
            if not isInteger(a):
                raise TypeError("gate parameter must be an integer")
        else:
            if a is not None:
                raise ValueError(f"a must be None for non-parameterized gates")
        self.a: int | None = a
            
        # second index - only applies for multi-qupit gates
        if gtype.has_multi_index:
            if j is None:
                raise ValueError(f"j must be provided for multi-qupit gates")
            assureValidIndex(j)
        else:
            if j is not None:
                raise ValueError(f"j must be None for single-qupit gates")
        self.j: int | None = j

    def __repr__(self) -> str:
        match self.type:
            case GateType.H: return f"h({self.i})"
            case GateType.SA: return f"s_a({self.a}, {self.i})"
            case GateType.CA: return f"c_a({self.a}, {self.i}, {self.j})"
            case GateType.ZA: return f"z_a({self.a}, {self.i})" 
            case GateType.XA: return f"x_a({self.a}, {self.i})"
            case GateType.S: return f"s({self.i})"
            case GateType.C: return f"c({self.i}, {self.j})"
            case GateType.Z: return f"z({self.i})"
            case GateType.X: return f"x({self.i})"
            case GateType.M: return f"m({self.i})"
            
            case _: raise AssertionError("unknown gate encoutered in __repr__")

    def __str__(self) -> str:
        string = f"gate type: {self.type} \n"
        string += f"i: {self.i}, j: {self.j}, a: {self.a}"
        return string
        
        

class Circuit:
    """
    stores a  stabiliser circuit (cliffort + measurements)
    for odd-prime qupits
    """

    def __init__(self, dim: int, p: int):
        """

        Parameters
        ----------
        dim : int
            number of qupits
        p : int
            qupit dimension (must be odd prime)

        """

        # number of qupits in circuit
        isDim(dim)
        self.dim: int = dim
 
        # qupit dimension
        assureOddPrime(p) 
        self.p: int = p

        # actual circuit (just a list of gates)
        self.gates: List[Gate] = []

        self.num_m: int = 0  # number of measurements

    def __len__(self) -> int:
        return len(self.gates)
    
    def __repr__(self) -> str:
        repr = ""
        repr += f"circ = Circuit({self.dim}, {self.p})\n"
        repr += "gates: \n"
        for gate in self.gates:
            repr += f"circ.{gate!r}" + "\n"
        return repr
        
    def __str__(self) -> str:
        string = ""
        for index, gate in enumerate(self.gates):
            string += f"{index}: {gate.type} " 
            string += f"{gate.i} -> {gate.j} (a: {gate.a})\n"
        return string


    @classmethod
    def random(cls, n: int, g: int, m: int, p: int, terminal_measurement: bool = True, with_params: bool = False, rng=None) -> Self:
        """
        Generates random circuit
        currently does not support classical control
        for each measurement, there is a classical variable which is just used to store the measurement result

        Parameters
        ----------
        n : int
            number of qupits in circuit
        g : int
            number of clifford gates in circuit
        m : int
            number of measurement gates in circuit
        p : int
            qupit dimension
        terminal_measurement : bool
            if true, all qupits are measured at the end
        with_params : bool
          if true, generate Pauli, S and CNOT gates with parameters
        rng : np.random.Generator | None
            random generator to be used, if None, use default_rng()

        Returns
        -------
        Circuit
            generated circuit
        """

        rng = rng or np.random.default_rng()

        isDim(n)
        if not isinstance(g, int) or isinstance(g, bool) or g < 1:
            raise ValueError(f"number of Clifford gates g must be positive integer, {g} given")
        if not isinstance(m, int) or isinstance(m, bool) or m < 0:
            raise ValueError(f"number of measurement gates m must be non-negative integer, {m} given")
        assureOddPrime(p)


        circ = cls(n, p)

        if with_params:
            gate_types =   (GateType.XA,
                            GateType.ZA, 
                            GateType.H, 
                            GateType.SA, 
                            GateType.CA
                            )

        else:
            gate_types = (GateType.X,
                        GateType.Z, 
                        GateType.H, 
                        GateType.S, 
                        GateType.C
                        )

        if n == 1:
            gate_types = [t for t in gate_types if not t.has_multi_index]


        # first add the clifford gates, 
        for _ in range(g):
            gtype: GateType = rng.choice(gate_types)

            # first index
            i: int = int(rng.integers(0, n))
                
            # second index only set for multi-qupit gates
            j: int | None = None
            if gtype.has_multi_index:
                while True:
                    j = int(rng.integers(0, n))
                    if j != i: break
                
            param = None
            #set parameters if applicable
            if gtype.has_param:
                param : int = int(rng.integers(0, p))

            circ.addGate(gtype, i, j, param)


        #now insert the measurement gates at random positions
        for _ in range(m):
            # index of qupit to be measured
            i: int = int(rng.integers(0, n))
            # position in circuit
            k = int(rng.integers(1,len(circ)+1))
            gate: Gate = Gate(GateType.M, i)
            circ.gates.insert(k, gate)
            circ.num_m += 1

        # if terminal measurement flag is set, measure all qupits at the end
        if terminal_measurement:
            for i in range(n):
                circ.addGate(GateType.M, i)

        return circ



    def addGate(self, type: GateType, i: int, j: int = None, a: int | None = None):

        assureValidIndex(i, dim=self.dim)
        if j is not None:
            assureValidIndex(j, dim=self.dim)
        
        gate: Gate = Gate(type, i, j, a)
        self.gates.append(gate)

        if a is not None and ( a >= self.p or a <= -self.p):
                raise ValueError(f"gate parameter a must be (signed) integer mod {self.p}, {a} given")

        # if this is a measurement gate, update measurement counter
        if type == GateType.M:
            self.num_m += 1

    def h(self, i: int):
        self.addGate(GateType.H, i)

    def s_a(self, i:int, a: int):
        self.addGate(GateType.SA, i, None, a)

    def z_a(self, i:int, a: int):
        self.addGate(GateType.ZA, i, None, a)

    def x_a(self, i:int, a: int):
        self.addGate(GateType.XA, i, None, a)

    def c_a(self, i:int, j: int, a: int):
        self.addGate(GateType.CA, i, j, a) 

    def s(self, i:int):
        self.addGate(GateType.S, i)

    def z(self, i:int):
        self.addGate(GateType.Z, i)

    def x(self, i:int):
        self.addGate(GateType.X, i)

    def c(self, i:int, j: int):
        self.addGate(GateType.C, i, j) 

    def m(self, i: int):
        """
        measures qupit i and puts result in classical register j
        if j is None, set j=i
        """
        self.addGate(GateType.M, i)

    def removeParams(self):
        """

        replaces gates with parameters with multiple non-paramterised gates
        repleaces gate G(i, j, a) with G(i, j) (a times)
        """
        
        new_gates = []
        for k, gate in enumerate(self.gates):
            if gate.type.has_param:
                match(gate.type):
                    case GateType.SA: new_type = GateType.S
                    case GateType.CA: new_type = GateType.C
                    case GateType.ZA: new_type = GateType.Z
                    case GateType.XA: new_type = GateType.X

                param = gate.a
                new_gates += param*[Gate(new_type, gate.i, gate.j)]

            else:
                new_gates.append(gate)
        
        self.gates = new_gates



    def runTableau(self, rng=None) -> np.ndarray:
        from .tableauSim import TableauSim

        rng = rng or np.random.default_rng()
        
        # initialise simulator
        sim = TableauSim(self.dim, self.p)

        # initialize list of results
        results: List[int] = []

        for index, gate in enumerate(self.gates):
            self.applyGate(sim, gate, results, rng)
        return np.array(results)

    
    def applyGate(self, sim, gate, results, rng=None):

        rng = rng or np.random.default_rng()
        
        match gate.type:
            case GateType.H: sim.h(gate.i)
            case GateType.SA: sim.s_a(gate.a, gate.i)
            case GateType.CA: sim.c_a(gate.a, gate.i, gate.j)
            case GateType.ZA: sim.z_a(gate.a, gate.i) 
            case GateType.XA: sim.x_a(gate.a, gate.i)
            case GateType.S: sim.s(gate.i)
            case GateType.C: sim.c(gate.i, gate.j)
            case GateType.Z: sim.z(gate.i)
            case GateType.X: sim.x(gate.i)

            case GateType.M:
                results.append(sim.measure(gate.i, rng=rng))   
    
    def runN(self, n: int, rng=None) -> np.ndarray:
        """ 
        runs the circuit n times

        Parameters
        ----------
        n : int
            times to run
        """
        from collections import Counter

        rng = rng or np.random.default_rng()

        if (not isinstance(n, int)) or n <= 0:
            raise ValueError(f"n must be positive integer, {n} given")

        results: List[List[int]] = []  # list of the results of the different runs

        for k in range(n):
            results.append(self.runTableau(rng))

        return np.array(results)

    def runAff(self, shots: int, rng=None) -> np.ndarray:
        from .affSim import AffFrame

        rng = rng or np.random.default_rng()

        frame = AffFrame(self.p, self.dim, shots)

        # initialize list of results
        results: List[int] = []
  
        for index, gate in enumerate(self.gates):
           if gate.type != GateType.M:
            self.applyGate(frame, gate, results)
           else:
               results.append(frame.m(gate.i, rng).tolist())

        return np.array(results).T
    
    def runPauli(self, shots: int, reference_results: np.ndarray, rng=None) -> np.ndarray:
        from .pauliFrame import PauliFrame

        rng = rng or np.random.default_rng()

        frame = PauliFrame(self.p, self.dim, shots-1, reference_results, rng)

        results: List[int] = []
        for gate in self.gates:
            res : np.array | None = frame.apply_gate(gate, rng)
            if res is not None:
                results.append(res.tolist())

        # reorder results
        results_reordered : List[List[int]] = [list(row) for row in zip(*results)]
        results_reordered.append(reference_results)
        
        return np.array(results_reordered)

    def toSdim(self):  # exports circuit as sdim circuit object
        from sdim.circuit import Circuit as SdimCircuit

        sdim_circ = SdimCircuit(self.dim, self.p)
        for gate in self.gates:
            match gate.type:
                case GateType.H: sdim_circ.add_gate('H', gate.i)
                case GateType.SA: raise NotImplementedError("Export to sdim not implemented for gates with parameters")
                case GateType.CA: raise NotImplementedError("Export to sdim not implemented for gates with parameter") 
                case GateType.ZA: raise NotImplementedError("Export to sdim not implemented for gates with parameter") 
                case GateType.XA: raise NotImplementedError("Export to sdim not implemented for gates with parameter")
                case GateType.S: sdim_circ.add_gate("S", gate.i)
                case GateType.C: sdim_circ.add_gate("C", gate.i, gate.j)
                case GateType.Z: sdim_circ.add_gate("Z", gate.i)
                case GateType.X: sdim_circ.add_gate("X", gate.i)
                case GateType.M: sdim_circ.add_gate("M", gate.i)
                case _: 
                    raise NotImplementedError(f"Export to sdim not implemented for {gate.type}")
        return sdim_circ
    
    def _getCirqGate(self, gate: Gate):
        """
        helper function for toCirq method
        returns cirq.Gate object, first index, second index or None for lagsim gate object representinmg a clifford gate 
        """
        from .cirq_qutrits import QutritXGate, QutritZGate, QutritHGate, QutritSGate, QutritCNOTGate

        if gate.type == GateType.C and gate.j == None:
            raise AssertionError("CNOT gate must have two indices")
        
        match gate.type:
            case GateType.H: return QutritHGate(), gate.i, None
            case GateType.SA: raise NotImplementedError("Export to Cirq not implemented for gates with parameters")
            case GateType.CA: raise NotImplementedError("Export to Cirq not implemented for gates with parameter") 
            case GateType.ZA: raise NotImplementedError("Export to Cirq not implemented for gates with parameter") 
            case GateType.XA: raise NotImplementedError("Export to Cirq not implemented for gates with parameter")
            case GateType.S: return QutritSGate(), gate.i, None
            case GateType.C: return QutritCNOTGate(), gate.i, gate.j
            case GateType.Z: return QutritZGate(), gate.i, None
            case GateType.X: return QutritXGate(), gate.i, None
            case GateType.M: raise AssertionError("_getCirqGate should not be called for measurement gates")
    
    def toCirq(self):
        """exports circuit to Cirq circuit onject
        """
        import cirq

        if self.p != 3:
            raise NotImplementedError("export to Cirq only implemented for qutrits (p=3)")

        #generate qupits
        qupits = [cirq.LineQid(i, dimension=3) for i in range(self.dim)]

        if self.gates[0].type == GateType.M:
            raise NotImplementedError("export to Cirq not implemented for circuits starting with measurement")
   
        measure_index = 0  # index for labeling the measurements by the order they apear in the circuit
        #create cirq circuit with first gate     
        _gates = self.gates.copy()  # copy gate list so we can pop first gate
        first_gate, first_i, first_j = self._getCirqGate(_gates.pop(0))
        if  first_j == None:
            circ = cirq.Circuit(first_gate.on(qupits[first_i]))
        else:
            circ = cirq.Circuit(first_gate.on(qupits[first_i], qupits[first_j]))

        #append all other gates to cirq circuit
        for gate in _gates:
            if gate.type == GateType.M:
                circ.append(cirq.measure(qupits[gate.i], key=f"{measure_index}"))
                measure_index += 1
                continue    
            cirq_gate, i, j = self._getCirqGate(gate)
            if  j == None:
                circ.append(cirq_gate((qupits[i])))
            else:
                circ.append(cirq_gate.on(qupits[i], qupits[j]))

        return circ