import cirq
import numpy as np

omega = np.exp(2*np.pi*1j/3)


class QutritXGate(cirq.Gate):
    """A gate that adds one in the computational basis of a qutrit.

    This gate acts on three-level systems. In the computational basis of
    this system it enacts the transformation U|x〉 = |x + 1 mod 3〉, or
    in other words U|0〉 = |1〉, U|1〉 = |2〉, and U|2> = |0〉.
    """

    def _qid_shape_(self):
        # By implementing this method this gate implements the
        # cirq.qid_shape protocol and will return the tuple (3,)
        # when cirq.qid_shape acts on an instance of this class.
        # This indicates that the gate acts on a single qutrit.
        return (3,)

    def _unitary_(self):
        # Since the gate acts on three level systems it has a unitary
        # effect which is a three by three unitary matrix.
        return np.array([[0, 0, 1],
                        [1, 0, 0],
                        [0, 1, 0]])

    def _circuit_diagram_info_(self, args):
        return '[X]'
    
class QutritZGate(cirq.Gate):
    """
    """

    def _qid_shape_(self):

        return (3,)

    def _unitary_(self):

        return np.array([[1, 0, 0],
                        [0, omega, 0],
                        [0, 0, omega**2]])

    def _circuit_diagram_info_(self, args):
        return '[Z]'
    
class QutritHGate(cirq.Gate):
    """
    """

    def _qid_shape_(self):

        return (3,)

    def _unitary_(self):

       return (1/np.sqrt(3)) * np.array([[1, 1, 1],
                        [1, omega, omega**2],
                        [1, omega**2, omega]])

    def _circuit_diagram_info_(self, args):
        return '[H]'
    
class QutritSGate(cirq.Gate):
    """
    """

    def _qid_shape_(self):

        return (3,)

    def _unitary_(self):

        return np.array([[1, 0, 0],
                        [0, 1, 0],
                        [0, 0, omega]])

    def _circuit_diagram_info_(self, args):
        return '[S]'
    
class QutritCNOTGate(cirq.Gate):
    """
    """

    def _qid_shape_(self):

        return (3, 3)

    def _unitary_(self):

        return np.array([[1, 0, 0, 0, 0, 0, 0, 0, 0],
                         [0, 1, 0, 0, 0, 0, 0, 0, 0],
                         [0, 0, 1, 0, 0, 0, 0, 0, 0],
                         [0, 0, 0, 0, 0, 1, 0, 0, 0],
                         [0, 0, 0, 1, 0, 0, 0, 0, 0],
                         [0, 0, 0, 0, 1, 0, 0, 0, 0],
                         [0, 0, 0, 0, 0, 0, 0, 1, 0],
                         [0, 0, 0, 0, 0, 0, 0, 0, 1],
                         [0, 0, 0, 0, 0, 0, 1, 0, 0]])

    def _circuit_diagram_info_(self, args):
        return cirq.CircuitDiagramInfo(wire_symbols=(f"C", f"X"))


if __name__ == "__main__":

    # Here we create a qutrit for the gate to act on.
    q0 = cirq.LineQid(0, dimension=3)
    q1 = cirq.LineQid(1, dimension=3)



    # We can now enact the gate on this qutrit.
    circuit = cirq.Circuit(QutritXGate().on(q0))
    circuit.append(QutritXGate().on(q1))
    #circuit.append(QutritXGate().on(q0))
    #circuit.append(QutritHGate().on(q0))
    circuit.append(QutritCNOTGate().on(q0, q1))
    circuit.append(cirq.measure(q0, key='0'))
    circuit.append(cirq.measure(q1, key='1'))
    circuit.append(cirq.measure(q0, key='2'))
    circuit.append(cirq.measure(q1, key='3'))

    # When we print this out we see that the qutrit is labeled by its dimension.
    print(circuit)

    shots = 10
    sim = cirq.Simulator()
    result = sim.run(circuit, repetitions=shots)

    cirq_reslist = [v for k, v in sorted(result.records.items(), key=lambda x: int(x[0]))]
    rearranged_results = [[] for shot in range(shots)]
    for shot in range(shots):
        for i in range(len(result.records)):
        # print(cirq_reslist[i][shot][0][0])
            rearranged_results[shot].append(int(cirq_reslist[i][shot][0][0]))
        rearranged_results[shot] = tuple(rearranged_results[shot])

    

    



    print(rearranged_results)