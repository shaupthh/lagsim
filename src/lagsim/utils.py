# -*- coding: utf-8 -*-
"""
@author: Sascha Haupt
"""

from typing import Any
from numbers import Integral

def isInteger(n: Any) -> bool:
    return isinstance(n, Integral) and not isinstance(n, bool)


def isDim(d: Any) -> None:
    """assures that d is a valid dimension
    raises: ValueError if d is not a positive integer"""
    
    if not isInteger(d) or d <= 0:
        raise ValueError(f"{d} is not a valid dimension")

def assureValidIndex(i: Any, dim: int | None = None) -> None:
    """
    assures that i is a valid index (for dimension dim, if provided)
    """
    if dim is None:  # no dimension specified:
        if not isInteger(i) or i < 0:
            raise ValueError(f"{i} is not a valid index")
    elif not isInteger(i) or i < 0 or i >= dim:
        raise ValueError(f"{i} is not a valid index for dimension {dim}")

def assureOddPrime(p: Any) -> None:
    """
    assures that p is an integer and an odd prime
    """
    if not isInteger(p):
        raise TypeError("qupit dimension must be an integer")
    if p == 3:
        return
    if p < 3 or p % 2 == 0 or p % 3 == 0:
        raise ValueError(f"qupit dimension must be an odd prime, {p} given")
    i: int = 5
    while i * i <= p:
        if p % i == 0 or p % (i + 2) == 0:
            raise ValueError(f"qupit dimension must be an odd prime, {p} given")
        i += 6
    

        
  