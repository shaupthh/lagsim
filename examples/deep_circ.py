
def deep_circuit(n: int, p: int, depth: int):
    from lagsim import Circuit, GateType
    import random as rnd
    # example of a deep circuit, alson used in sdim paper
    # on each qupitis acted upon by k local gates, then all qupits are entangled with each other and then all are measured
    #
    n = 10
    k = depth-n

    circ = Circuit(n, p)

    # apply k local clifford gates to each qupit
    for i in range(n):
        for j in range(k):
            gtype: GateType = rnd.choice(
                [GateType.X,
                GateType.Z,
                GateType.H,
                GateType.S])
            circ.addGate(gtype, i)

    # CNOT between each qupit and the next one
    for i in range(n-1):
        circ.addGate(GateType.C, i, i+1)

    # measure all qupits

    for i in range(n):
        circ.addGate(GateType.M, i)

    return circ

if __name__ == "__main__":
    n = 10
    p= 17
    depth = 1_000
    shots = 10
    circ = deep_circuit(n, p, depth)
    res = circ.runAff(shots)
    print(res)