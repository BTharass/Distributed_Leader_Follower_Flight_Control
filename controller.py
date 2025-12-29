import numpy as  np
import random



    
class control_inputs:
    def __init__(self,env):
        self.env = env
    #Speed limiter function
    def potential_generator(self,idx_1,idx_2) : 
        a = 625 
        b = 1
        D = 30 
        R_star = 0.52

        p_cap_ij = 1# to be written properly 

        term_1 = b/((np.linalg.norm(p_cap_ij)**2)-(4*R_star**2))
        term_2 = a*(np.log((4*D**2)-(p_cap_ij)**2))

        V = term_1 - term_2

        return V
    # gotta cehck if the above is a matrix 
    
    def compute(self,state):
        for i in self.env.neighbor_indices[self.env.current_agent_idx] :
            a += -1*() - () 
            b +=
            c +=  
        return [a,b,c]
  





    

