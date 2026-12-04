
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


if __name__ == "__main__":

    circ, s = bv(40, 3, prt=False, return_s=True)
    res = circ.runAff(10)
    print(f"s: {s}")
    print(f"results: {res}")
