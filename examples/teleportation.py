
from lagsim import AffFrame

p = 71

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
