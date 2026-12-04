"""
@author: Sascha Haupt
"""

import numpy as np
from typing import List
from .utils import isDim, assureOddPrime, assureValidIndex

class AffFrame: 
    """
    Affine frame simulator: for each simulation run, only a sample from
    the affine Lagrangian subspace corresponding to the current stabilizer state is tracked.
    This is possible due to the non-contextuality of the odd-prime stabilizer fragment.
    """ 

    def __init__(self, p: int, n: int, shots: int, rng=None) -> None:


        isDim(n)
        isDim(shots)
        assureOddPrime(p)
        
        self.p : int = p                        # qupit dimension
        self.n : int = n                        # number of qupits
        self.shots : int = shots                # number of shots

        rng = rng or np.random.default_rng()
        
        # determine datatype and min / max values for samples
    
        for dtype in (np.int8, np.int16, np.int32, np.int64):

            # save min / max value of x, such that +-(x+-p*x) can still be computed without overflow
            max_value = np.iinfo(dtype).max // (self.p + 1)
            min_value = - max_value 

            if self.p <= max_value: # also implies -p > min_value
                self.datatype = dtype
                self.min_value = min_value
                self.max_value = max_value
                break
        else:       # loop completed without break
            raise ValueError("qupit dimension too high")


        # initilaize tableau: zblock: random, xblock: zeros
        z_block = rng.integers(0, self.p, size=(self.n, self.shots), dtype=self.datatype)
        x_block = np.zeros((self.n, self.shots), dtype=self.datatype)
        self.tableau = np.vstack((z_block, x_block))

    def __repr__(self) -> str:

        ret: str = f"AffFrame(p={self.p}, n={self.n})\n" 
        ret += "Tableau:\n" + str(self.tableau)
        return ret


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

    def x(self, i: int):
        """

        Parameters
        ----------
        i : int
        qupit Index

        Returns
        ---------
        None
        """

        assureValidIndex(i, self.n)

        self.lazy_modulo(i)
        self.tableau[self.n+i, :] +=1
 
    def z(self, i: int):
        """

        Parameters
        ----------
        i : int
        qupit Index

        Returns
        ---------
        None
        """

        assureValidIndex(i, self.n)

        self.lazy_modulo(i)
        self.tableau[i, :] +=1

    def x_a(self, a: int | np.ndarray, i: int) -> None:
        """

        Parameters
        ----------
        i : int
        qupit Index

        a: int | np.ndarray
        gate parameter or list of gate parameters for each frame 

        Returns
        ---------
        None
        """

        assureValidIndex(i, self.n)

        self.lazy_modulo(i)
        self.tableau[self.n+i, :] += a

    def z_a(self, a: int, i: int):

        assureValidIndex(i, self.n)

        self.lazy_modulo(i)
        self.tableau[i, :] += a

    def h(self, i: int):
        """

        Parameters
        ----------
        i : int
        qupit Index

        Returns
        ---------
        None
        """

        assureValidIndex(i, self.n)

        self.lazy_modulo(i)

        # set colum x_i to -z_i and z_i to x_i
        tableau_z_i = self.tableau[i, :].copy()
        self.tableau[i] = self.tableau[self.n+i, :]
        self.tableau[self.n+i, :] = -tableau_z_i

    def s(self, i: int):
        """

        Parameters
        ----------
        i : int
        qupit Index

        Returns
        ---------
        None
        """

        assureValidIndex(i, self.n)

        self.lazy_modulo(i)
        # set column z_i to z_i + x_i
        self.tableau[i, :] += self.tableau[self.n+i, :]  # linear part
        self.lazy_modulo(i)  # needed to avoid possible overflow
        self.tableau[i, :] -= pow(2, -1, self.p)        # affine part


    def c(self, i: int, j: int):
        """
        
        Parameters
        ----------
        i : int
            index of first qupit
        j : int
            index of secodn qupit
        Returns
        ----------
        None
        """

        assureValidIndex(i, self.n)
        assureValidIndex(j, self.n)

        self.lazy_modulo(i)
        self.lazy_modulo(j)
        #set column z_i to z_i - z_j
        # and        x_j to x_j + x_i
        if j is None:
            raise AssertionError("j must be set for CNOT gate")
        self.tableau[i, :] -= self.tableau[j, :]
        self.tableau[self.n+j, :] += self.tableau[self.n+i, :]


    def s_a(self, a: int, i: int):
        """

        Parameters
        ---------
        i : int 
            qupit index
        a : int     
            gate parameter
        Returns
        ---------
        None
        """

        assureValidIndex(i, self.n)

        self.lazy_modulo(i)

        # set column z_i to z_i + a* x_i
        self.tableau[i, :] += a * self.tableau[self.n+i, :] # linear part
        self.lazy_modulo(i)  # needed to avoid possible overflow
        self.tableau[i, :] -= a * pow(2, -1, self.p)        # affine part


    def c_a(self, a: int | np.ndarray, i: int, j: int):
        """

        Parameters
        ---------
        i : int 
            index of first qupit
        j : int
            index of second qupit
        a : int | np.ndarray    
            gate parameter
        Returns
        ---------
        None
        """

        assureValidIndex(i, self.n)
        assureValidIndex(j, self.n)

        self.lazy_modulo(i)
        self.lazy_modulo(j)

        #set column z_i to z_i - z_j
        # and        x_j to x_j + x_i
        if j is None:
            raise AssertionError("j must be set for CNOT gate")
        self.tableau[i, :] -= a * self.tableau[j, :]
        self.tableau[self.n+j, :] += a * self.tableau[self.n+i, :]

    def m(self, i: int, rng=None) -> np.ndarray:
        """
        performs measurement of ith qupit in Z basis
        

        Parameters
        ----------
        i : int
            qupit index
       
        Returns
        -------
        np.ndarray
            array of measurement results (s samples)
        """

        assureValidIndex(i, self.n)

        rng = rng or np.random.default_rng()

        # collapse Frame
        self.tableau[i, :] = rng.integers(0, self.p, size=self.shots)

        # measurement result
        return self.tableau[i+self.n, :] % self.p