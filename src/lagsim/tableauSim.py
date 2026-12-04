# -*- coding: utf-8 -*-
"""
@author: Sascha Haupt
"""
import numpy as np
Matrix = np.matrix

from .utils import isDim, assureOddPrime, assureValidIndex


class TableauSim():
    """ """


    def __init__(self, dim: int, p: int) -> None:
        """generates tableau for |0>^dim state"""

        assureOddPrime(p)
        self.p: int = p

        isDim(dim)
        self.dim: int = dim

        # determine datatype and min / max values for samples
         
        for dtype in (np.int8, np.int16, np.int32, np.int64):

            # save min / max value of x, such that +-(x+-p*x^2) can still be computed without overflow
            max_value = np.iinfo(dtype).max // (self.p + 1)**2 
            min_value = -max_value 

            if self.p <= max_value: # also implies -p > min_value
                self.datatype = dtype
                self.min_value = min_value
                self.max_value = max_value
                break
        else:       # loop completed without break
            raise ValueError("qupit dimension too high")

        eye = np.identity(dim, dtype=self.datatype)
        zero = np.zeros((dim, dim), dtype=self.datatype)   
        phases = np.zeros(dim, dtype=self.datatype)
        self.tableau = np.column_stack([eye, zero, phases.T])        # stabliser, tableau (phases in  last column)
        self.destab_tableau = np.column_stack([zero, eye])           # destabliser tableau (without phases)

        self.j = np.block([[zero, eye], [-eye, zero]])


    def __repr__(self) -> str:

        ret: str = f"TableauSim(dim={self.dim}, p={self.p})\n" 
        ret += "Tableau:\n" + str(self.tableau) + "\nDestabiliser tableau:\n" + str(self.destab_tableau)
        return ret
    
    
    def lazy_modulo(self, i: int):
        """
        performs modulo on columns i, i+dim if data in that column 
        exceeds range that can safely be handled by self.datatype
        """
        zcol = self.tableau[:, i]
        xcol =self.tableau[:, self.dim+i]

        if zcol.max() > self.max_value or zcol.min() < self.min_value:
            zcol %= self.p

        if xcol.max() > self.max_value or xcol.min() < self.min_value:
            xcol %= self.p

        destab_zcol = self.destab_tableau[:, i]
        destab_xcol =self.destab_tableau[:, self.dim+i]

        if destab_zcol.max() > self.max_value or destab_zcol.min() < self.min_value:
            destab_zcol %= self.p

        if destab_xcol.max() > self.max_value or destab_xcol.min() < self.min_value:
            destab_xcol %= self.p


    

    ### non-pauli clifford gates ###

    def h(self, i: int) -> None:
        """
        adamard gate /  "symplectic Fourier Transform" 
            sets column x_i to -z_i and z_i to x_i

        Parameters
        ----------
        i : int
            qupit index

        Returns
        -------
        None
            """

        assureValidIndex(i, self.dim)
        
        self.lazy_modulo(i)

        tableau_z_i = self.tableau[:, i].copy()  # store temp values of tableau and shift
        self.tableau[:, i] = self.tableau[:, self.dim+i] 
        self.tableau[:, self.dim+i] = -tableau_z_i 

        destab_tableau_z_i = self.destab_tableau[:, i].copy()  # store temp values of destab tableau 
        self.destab_tableau[:, i] = self.destab_tableau[:, self.dim+i]
        self.destab_tableau[:, self.dim+i] = -destab_tableau_z_i 

    def s_a(self, a: int, i: int) -> None:
        """performs the S_a operation from [Comfort2022]:
            sets colum z_i to z_i + a * x_i """

        assureValidIndex(i, self.dim)
        
        self.lazy_modulo(i)

        self.tableau[:, 2*self.dim] -= a * (self.tableau[:, self.dim+i]) * pow(2, -1, self.p)  
        self.lazy_modulo(i)
        self.tableau[:, i] += a * self.tableau[:, self.dim+i]
        self.destab_tableau[:, i] += a * self.destab_tableau[:, self.dim+i]


    def s(self, i: int) -> None:
        """performs the S_1 operation from [Comfort2022]:
            sets colum z_i to z_i + x_i """
        self.s_a(1, i)

    def c_a(self, a: int, i: int, j: int) -> None:
        """performs the C_a operation from [Comfort2022]):
            sets colum z_i to z_i - a * z_j
            and        x_j to x_j + a * x_i
            """

        assureValidIndex(i, self.dim)
        assureValidIndex(j, self.dim)
        
        self.lazy_modulo(i)
        self.lazy_modulo(j)

        self.tableau[:, i] -= a * self.tableau[:, j]
        self.tableau[:, self.dim+j] += a * self.tableau[:, self.dim+i]

        self.destab_tableau[:, i] -= a * self.destab_tableau[:, j]
        self.destab_tableau[:, self.dim+j] += a * self.destab_tableau[:, self.dim+i]


    def c(self, i: int, j: int) -> None:
        """
        cnot i, j
        """
        self.c_a(1, i, j)


    ### Pauli gates ###

    def x_a(self, a: int, i: int) -> None:
        """
        performs Pauli X^a gate on ith qupit
        phases -> phases -  a * z_i

        Parameters
        ----------
        a : int
            gate parameter
        i : int
            qupit index

        Returns
        -------
        None
        """

        assureValidIndex(i, self.dim)
        
        self.lazy_modulo(i)

        self.tableau[:, 2*self.dim] -= a *  self.tableau[:, i]

    def x(self, i: int) -> None:
        """
        performs Pauli X gate on ith qupit
        """
        self.x_a(1, i)

    def z_a(self, a, i: int) -> None:
        """
        performs Pauli Z^^a gate on ith qupit
        phases -> phases - a * x_i

        Parameters
        ----------
        i : int
            qupit index

        Returns
        -------
        None
        """

        assureValidIndex(i, self.dim)
        
        self.lazy_modulo(i)

        self.tableau[:, 2*self.dim] += a * self.tableau[:, i+self.dim]
        # self.phases %= self.p

    def z(self, i: int) -> None:
        """
        perfroms Pauli Z gate on ith qupit

        Parameters
        ----------
        i : int
            qupit index

        Returns
        -------
        None
        """

        return self.z_a(1, i)

    def detMeasure(self, i: int) -> int:
        """
        Returns the result of a measurement of qupit i in computational basis,
        under the assumption that this is deteministically measurable

        Parameters
        ----------
        i : int
           index of qupit to be emasured

        Returns
        -------
        int: measurement result

        """
        # self.modulo()
        self.destab_tableau[:, self.dim+i] %= self.p
        self.tableau[:, 2*self.dim] %= self.p


        res = np.sum(self.destab_tableau[:, self.dim+i] * self.tableau[:, 2*self.dim])

        return int(-res % self.p) 


    def measure(self, i: int,  rng=None) -> int:
        """
        Returns the result of a measurement of qupit i in computational basis
        if the measurement is stochastic, collapses the state

        Parameters
        ----------
        i : int
            index of qupit to be emasured

        Returns
        -------
        int: measurement result

        """

        assureValidIndex(i, self.dim)

        rng = rng or np.random.default_rng()

        self.tableau[:, self.dim+i] %= self.p

        # find generator in tableau that does not commute with z_i
        # ( <-> g_j_x_i != 0)
        nonzero_rows = np.nonzero(self.tableau[:, self.dim+i])[0]  # rows where x_i is not zero
        if len(nonzero_rows) == 0: 
            return self.detMeasure(i)  # ith qupit can be measured deterministically
        else:
            k = nonzero_rows[0]
            # found a generator not commuting with z_i
            # exponentiate that generator so that its x_i entry becomes 1

            self.tableau[k, :] %= self.p
            factor = pow(int(self.tableau[k, self.dim+i]), -1, self.p) # multiplicative inverse modulo p
            self.tableau[k, :] *= factor
            

            m = self.tableau[k, :].copy() % self.p
            
            # replace this generator by observable z_i
            self.tableau[k, :].fill(0)
            self.tableau[k, i] = 1

            # replace destab row k with m
            self.destab_tableau[k, :] = m[:-1]   # we do not track the destab phases, so only assign the generator part
        
        result = rng.integers(0, self.p)
        self.tableau[k, 2*self.dim] = -result   # set result

        self.lazy_modulo(i)

        # mask kth row
        kmask = np.ones(self.dim, dtype=bool)
        kmask[k] = False

        # make all stabilisers commute with z_i
        xi_mask = self.tableau[:, self.dim+i] != 0   # mask rows where x_i != 0
        mask = kmask & xi_mask
        self.tableau[mask, :] %= self.p
        self.tableau[mask, :] -= (self.tableau[mask, self.dim+i][:, None] * m)

        # make all destabilisers except k commute with z_i
        xi_mask = self.destab_tableau[:, self.dim+i] != 0   # mask rows where x_i != 0
        mask = kmask & xi_mask
        self.destab_tableau[mask, :] %= self.p
        self.destab_tableau[mask, :] -= (self.destab_tableau[mask, self.dim+i][:, None] * m[:-1])  # m[:-1] because destab tableau has no phases
          
        return int(result)
