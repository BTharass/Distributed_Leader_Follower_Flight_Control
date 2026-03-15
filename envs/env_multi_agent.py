import numpy as np
import csv 
import math 
# from controller import control_inputs
# from kalman_filter_final import KF
# from kalman_filter_matlab_CV_TOOLBOX import KF

from scipy.integrate import solve_ivp
from scipy.spatial import cKDTree

import matplotlib.pyplot as plt
import matplotlib.patches as patches

import matlab.engine

class GuardianEnv:
    #intha dt is called samplong period and it has to come from some inout fiel or something 
    def __init__(self, dt=0.001, num_followers=2):
        self.dt = dt
        self.num_followers = num_followers
        
        

        self.render_initialized = 0

        self.q12_seq = []
        self.shape_vec_seq = []
        self.shape_vec_z_seq = []
        self.k_list = []
        self.error_list = []
        self.error_vel_list = []
        self.q12_seq_z = []
###########################################################################################################
        self.t = 0.0
        self.initial_states, self.integrals = self.generate_positions(num_followers)
        # print("check_maxxxxxxingggg",self.integrals)
        self.l_i = 0.002
        self.leader_state = self.initial_states[0]

        self.pos_states = [state[0:3] for state in self.initial_states]

        self.p_caps = [np.zeros((3,1)) for i in range(num_followers+1)]

        # self.controller_obj = control_inputs(self)
    
        # self.eng = matlab.engine.start_matlab()
        # self.eng.kf_init(nargout=0)
        # Parameters from paper
        # self.alpha = -0.1
        # self.beta = 10
        # self.r1 = 0.9
        # self.rc = 0.1


    def get_neighbor_indices(self,poses, radius):
        # points = [state[0:3] for state in self.current_states]
        points = poses
        """
        Args:
            points: A nested list of 3D coordinates [[x,y,z], [x,y,z], ...]
            radius: The search radius r
            
        Returns:
            A nested list of indices for neighbors within radius r.
        """
        # 1. Convert to numpy array for high-performance C-contiguous memory
        points_array = np.asarray(points)

        # 2. Build the KD-Tree (Spatial indexing)
        # This partitions the 3D space so we don't have to check every point
        tree = cKDTree(points_array)

        # 3. Query the tree against itself
        # This finds all pairs within distance 'r' extremely fast
        # Result is a list of lists, where index i contains neighbors of point i
        indices = tree.query_ball_tree(tree, r=radius)

        # 4. Remove self-indices (Optional but "Smart")
        # The tree includes the point itself (distance 0). 
        # Since you asked for "other" points, we remove index 'i' from list 'i'.
        # We use a list comprehension for speed.
        clean_indices = [
            [idx for idx in neighbors if idx != i]
            for i, neighbors in enumerate(indices)
        ]

        return clean_indices
    

    def system_ode(self, t, states):
        # state = [x y z theta phi omega v]
        #linger : state sariya varutha nu 
        states = list(states)

        
       
        states = [states[i:i+7] for i in range(0, len(states), 7)]
  
        state_dot_collective = []
        poses = [state[0:3] for state in states]

        # neighbor_indices = self.get_neighbor_indices(poses,30)
        
        # thetas phis omegas is correvt
        thetas,phis = [[state[3] for state in states],[state[4]  for state in states]]

        omegas = [state[5] for state in states]

        for i in range(0,self.num_followers+1) : 

            #theta phi omega anol is correvt 
            theta, phi = thetas[i],phis[i]
            omega = omegas[i]
            print("sekking1",thetas)
            print("sekking2",omegas)
            print("sekking3",phis)

            # is correvt 
            q_i = np.array([[states[i][6],states[i][5]*self.l_i]]).T

            q_1 = np.array([[states[0][6],states[0][5]*self.l_i]]).T # state[0] is the state of the leader


            
            # Initialize state_dot
            state_dot = np.zeros((7,1))

            #t_i is correvt 
            t_i = [[np.cos(phi)*np.cos(theta)],
                    [np.sin(phi)],
                    [np.cos(phi)*np.sin(theta)]] 
            
            #n_i is correvt 
            n_i = [[-np.cos(phi)*np.sin(theta)],
                    [0.0],
                    [np.cos(phi)*np.cos(theta)]]
            
            #H_i is correvt 
            H_i = np.hstack([t_i , n_i]).T
           

            # to_be_filled : control inputs from here only you should call 
            # a,b,c = self.compute(i,states,t_i,n_i,neighbor_indices[i])

            #jumping to see if the control inputs are correct 
            a,b,c = self.control_inputs[i]

            if type(a) != int : 
                a = float(a[0][0])
                b = float(b[0][0])

            # a,b,c = [0,0,0]
            #========================================================================
            # TODO: Calculate the state derivatives and store them to state_dot[0:12]
            #========================================================================

            #ODE MATRIX-I 
            state_dot[0:3,] = H_i.T @ q_i # correct 

            #ODE MATRIX-II
            hhhhhhhbbbbbhhhh = np.array([[b/self.l_i,a]]).T
            state_dot[5:,] = hhhhhhhbbbbbhhhh

            #ODE MATRIX-III
            state_dot[4,] = c

            #ODE MATRIX-IV
            state_dot[3,] = omega 


            #changing the state_dot from 7x1 to a list 
            state_dot = state_dot.T.tolist()[0] # i have done some beating around the bush

            state_dot_collective+=state_dot

        return state_dot_collective
    

    def update_integral(self, idx, state):
        # state = [x y z theta phi omega v]       
        
        theta,phi = state[3:5]

    

   

        q_1 = np.array([[self.current_states[0][6],self.current_states[0][5]*self.l_i]]).T


        
        t_i = [[np.cos(phi)*np.cos(theta)],
                [np.sin(phi)],
                [np.cos(phi)*np.sin(theta)]] 
        
        n_i = [[-np.cos(phi)*np.sin(theta)],
                [0.0],
                [np.cos(phi)*np.cos(theta)]]
        
        H_i = np.hstack([t_i , n_i]).T

        aaaa = bool(0 in self.neighbor_indices[idx]) * H_i.T @ q_1 * self.dt
        print("check maxxing",aaaa.shape)

        #this is correvt
        return bool(0 in self.neighbor_indices[idx]) * H_i.T @ q_1 * self.dt
    
    def p_cap(self,states,idx) : 
        
        p_cap = np.array(states[idx][0:3]).reshape(3,1) - self.integrals[idx] # note : the integral update aaitu than solver kulla poguth so this guy (self.integrals[idx]) is correct 



        return p_cap 


    def del_potential(self,states,idx_i,idx_j) : 
        a = 625 
        b = 1
        D = 30 
        R_star = 0.52

        #this is correct 
        p_cap_ij = self.p_caps[idx_i]-self.p_caps[idx_j]# to be written properly 

        r = np.linalg.norm(p_cap_ij)

        # term_1 = b/((np.linalg.norm(p_cap_ij)**2)-(4*R_star**2))
        # term_2 = a*(np.log((4*D**2)-(p_cap_ij)**2))

        #checked correct only 
        dv_div_dr = (-1*b*2*r)/((r**2-4*R_star**2)**2)  + (2*a*r)/(4*D**2 - r**2)

        del_v = dv_div_dr * (p_cap_ij/r)

        



        return del_v
    
    def theta_cap(self,idx) : 
        return self.current_states[idx][3] - bool(0 in self.neighbor_indices[idx]) * self.current_states[0][3]
    
    def phi_cap(self,idx) : 
        return self.current_states[idx][4] - bool(0 in self.neighbor_indices[idx]) * self.current_states[0][4]

    

    def compute_const_control_input(self,idx_i,states=None,t_i=None,n_i=None,neighbors=None):

        # state = [x y z theta phi omega v]

        #linger : i assume this is correct 
        states = self.current_states
        theta,phi = states[idx_i][3:5]

        #is correvt 
        t_i = [[np.cos(phi)*np.cos(theta)],
                [np.sin(phi)],
                [np.cos(phi)*np.sin(theta)]] 
        
        #is correvt
        n_i = [[-np.cos(phi)*np.sin(theta)],
                [0.0],
                [np.cos(phi)*np.cos(theta)]]
        
        a,b,c = 0,0,0

        if idx_i!=0 : 
            # neighbor indices is correvt 
            for idx_j in self.neighbor_indices[idx_i] :
                
                a += (-1*(((((self.p_caps[idx_i]-self.p_caps_prev[idx_i])/self.dt).T)-
                          
                         (((self.p_caps[idx_j]-self.p_caps_prev[idx_j])/self.dt).T))@t_i) 

                         - (self.del_potential(states,idx_i,idx_j).T @ t_i) )

            
                b += (-self.l_i*(self.theta_cap(idx_i)-self.theta_cap(idx_j)) 
                      
                      - (((((self.p_caps[idx_i]-self.p_caps_prev[idx_i])/self.dt).T)
                          -(((self.p_caps[idx_j]-self.p_caps_prev[idx_j])/self.dt).T))@n_i)

                          -(self.del_potential(states,idx_i,idx_j).T @ n_i) )
   

                c +=  -1 * (self.phi_cap(idx_i) - self.phi_cap(idx_j))
                
                # print(f"a value for the sake of {idx_i} oda {idx_j}",c)

        else : 
            a = 0
            b = 0
            c = 0
        return [a,b,c]
        



    
    def step(self):
        # duing the start of every step lets find the neighbors 
        self.neighbor_indices = self.get_neighbor_indices(self.pos_states,30) 
        print(self.neighbor_indices)
        self.states_of_this_timestep = self.current_states # the current_states is gonna chaneg insde the loop so we need this

        print("damereyyyyyy",self.current_states[0])
        print("damereyyyyyy",self.current_states[1])

        # [x y z theta phi omega v]

        #good to go 
        long_current_state_list = [i for current_states in self.current_states for i in current_states]
        # print("check_maxxing",long_current_state_list)

        # print("check maxxing",long_current_state_list)

     

        # updating the self.integrals with the state of the curremt time_step'
        #i dont think this where the intergal calculation has to happen
        # for i in range(self.num_followers+1) : 
        #     self.integrals[i] += self.update_integral(i,self.current_states[i]) # HAVR T

        self.p_caps_prev = self.p_caps
        for i in range(self.num_followers+1) : 
            
            self.p_caps[i] = self.p_cap(self.current_states,i)
           
        ################getting the control inputs for this timestep############################# 
        self.control_inputs = []   

        for i in range(self.num_followers+1) : 
                self.control_inputs.append(self.compute_const_control_input(idx_i=i)) 
        ########################################################################################
        ######rk45 method
        # sol = solve_ivp(self.system_ode, [self.t, self.t + self.dt],long_current_state_list, method='RK45') 
        #             # the follwoing shall be for the next timestep   
        # next_timestep_states_long_list = sol.y[:, -1]
        # self.t = sol.t[-1]
        #################

        #########################################euler######################################################
        state_dot = self.system_ode(t=0.1,states=long_current_state_list)

        next_timestep_states_long_list = np.array(long_current_state_list)+ self.dt * np.array(state_dot)

        next_timestep_states_long_list = next_timestep_states_long_list.tolist()
        ####################################################################################################


        #rather i think it should happen here 
        #this is the correct approach (voice record) (as in keeping it in the bottom of the time step)
        #note : obv you shuld updaet the integral with  this timstep's state not the next one's
        for i in range(self.num_followers+1) : 
            self.integrals[i] += self.update_integral(i,self.current_states[i]) # HAVR T


        # from long list back to nested list 
        self.current_states = [next_timestep_states_long_list[i:i+7] for i in range(0, len(next_timestep_states_long_list), 7)]

        for i in range(len(self.current_states)) : 
            angle = self.current_states[i][3]
            self.current_states[i][3] = (angle + np.pi) % (2 * np.pi) - np.pi


     

        # this time step pos_sattes becomes prev_pos_sattes for the next timestep
        self.prev_pos_states = [state[0:3] for state in self.states_of_this_timestep]
        #setting self.pos_states for the next timestep
        self.pos_states = [state[0:3] for state in self.current_states]


        p1 = self.current_states[0][:3]
        p2 = self.current_states[1][:3]

        dist_one_one = math.sqrt(
        (p1[0] - p2[0])**2 +
        (p1[1] - p2[1])**2 +
        (p1[2] - p2[2])**2
    )
        print("the distance between the one one ", dist_one_one)

    def reset(self):
        """Initialize positions and velocities."""
        self.current_states = self.initial_states
        self.t = 0.0


    def generate_positions(self,num_followers, min_d=1, enclose_radius=3, max_attempts=10000):
        """
        Generates a list of agent arrays with strictly separated positions within a sphere.
        
        Args:
            num_followers (int): Number of followers (total agents = num_followers + 1).
            min_d (float): Minimum distance required between any two agents.
            enclose_radius (float): Radius of the sphere to confine agents in.
            max_attempts (int): Safety break to prevent infinite loops if packing is impossible.
            
        Returns:
            list: A list of numpy arrays, each shape (6,).
        """
        total_agents = num_followers + 1
        # We store valid positions in a matrix first for vectorized distance checks (faster)
        valid_positions = np.zeros((total_agents, 3))
        count = 0
        attempts = 0
        
        while count < total_agents:
            print(count)
            if attempts > max_attempts:
                raise RuntimeError(f"Could not fit {total_agents} agents with min_d={min_d} in radius {enclose_radius}. Try increasing radius or decreasing min_d.")

            # 1. Generate a random point uniformly within a sphere
            # Generate random direction using Normal distribution
            direction = np.random.normal(size=3)
            # Normalize to get a unit vector
            direction /= np.linalg.norm(direction)
            # Generate random radius (cube root ensures uniform volume distribution)
            r = enclose_radius * (np.random.random() ** (1/3))
            
            candidate_point = direction * r
            
            # 2. Check distance against all currently accepted points
            if count == 0:
                # First point is always accepted
                valid_positions[count] = candidate_point
                count += 1
            else:
                # Vectorized distance calculation against all existing valid points
                # Calculate Euclidean distance between candidate and all existing points
                distances = np.linalg.norm(valid_positions[:count] - candidate_point, axis=1)
                
                # If the minimum distance found is greater than min_d, accept the point
                if np.min(distances) >= min_d:
                    valid_positions[count] = candidate_point
                    count += 1
                    attempts = 0 # Reset attempts after a success
                else:
                    attempts += 1

        # 3. Convert to the requested format: List of (6,) arrays
        agent_list = []
        agent_integral_list = [] # for the sake of that integral definiton of the p*
        for i in range(total_agents):
            agent_integral_list.append(np.zeros((3,1)))
            # Create array of shape (6,)
            agent_array = np.zeros(7)
            
            if i == 0 : 
                    agent_array[5] = 5.23333333333/8
                    agent_array[4] = 3.14/3
                    agent_array[6] = 1.8

            elif i == 1 : 
                    agent_array[5] = 5.23333333333/8
                    agent_array[4] = 3.14/3
                    agent_array[6] = 1.8
            # Assign x, y, z to the first 3 terms
            agent_array[:3] = valid_positions[i]
            agent_list.append(agent_array.tolist()) # now it is going to be of the shape [[x y z theta phi omega v],[x y z theta phi omega v],[x y z theta phi omega v]]
            
        return agent_list, agent_integral_list # agent_integral_list is just gonna be [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]


    def render_only_scatter(self,k, mode="rgb_array"):
        """Render agent positions in a 3D scatter plot."""

        # Initialize the 3D figure and axes only once
        if self.render_initialized < 2:
            self.fig = plt.figure()
            self.ax = self.fig.add_subplot(111, projection='3d')
            plt.ion()
            self.render_initialized += 1
            self.ax.set_xlim(-130, 130)
            self.ax.set_ylim(-130, 130)
            self.ax.set_zlim(-130, 130)
            self.ax.set_title("Agent Positions (3D)")

        x_max, y_max, z_max = 25, 25, 25
        self.ax.clear()
        self.ax.set_xlim(-x_max, x_max)
        self.ax.set_ylim(-y_max, y_max)
        self.ax.set_zlim(0, z_max)
        self.ax.set_title(f"Timestep: {k:.2f}")
        # Extract agent positions
        
        # [pursuer_pose,evader_pose]=self.val_states(states)
        [pursuer_pose]=self.val_states()

        # Plot evader
        # self.ax.scatter(evader_pose[0], evader_pose[1], evader_pose[2],
        #                 c='r', label='Evader', s=15)

        # Plot pursuers
        for i, pursuer in enumerate(pursuer_pose):
          
            self.ax.scatter(pursuer[0], pursuer[1], pursuer[2], c='b', s=15)
            self.ax.text(pursuer[0] + 1, pursuer[1] + 1, pursuer[2] + 1, f"P{i}", fontsize=8)

            # # Draw circular marker around pursuer (as a flat disk in XY plane)
            # theta = np.linspace(0, 2 * np.pi, 30)
            # r = 0.5
            # x = pursuer[0] + r * np.cos(theta)
            # y = pursuer[1] + r * np.sin(theta)
            # z = np.full_like(x, pursuer[2])  # flat circle at same Z
            # self.ax.plot(x, y, z, 'r-', linewidth=1)

        # self.ax.legend()
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    # used by the above render_only_scatter function 
    def val_states(self):

        states = self.current_states
        pos_nested_list = [np.array(state[:3]).reshape(3,1) for state in states]

        # pursuer_pose = np.hstack([states[0][:3,:],states[1][:3,:],states[2][:3,:]]).T   # (x, y, z) for pursuers
        poses = np.hstack(pos_nested_list).T
        # evader_pose = states[3][:3,:]    # (x, y, z) for evader
        # return [pursuer_pose,evader_pose]
        return [poses]
    
    # used by the above render_only_scatter function 
    def val_states_new(self):

        states = self.current_states
        pos_nested_list = [np.array(state[:3]).reshape(3,1) for state in states[1:]]

        # pursuer_pose = np.hstack([states[0][:3,:],states[1][:3,:],states[2][:3,:]]).T   # (x, y, z) for pursuers
        follower_poses = np.hstack(pos_nested_list).T
        evader_pose = np.array(states[0][:3]).reshape(3,1)    # (x, y, z) for evader
        # return [pursuer_pose,evader_pose]
        return [follower_poses,evader_pose]
    

def main():

    #creating all the required objects 
    env = GuardianEnv()
    Tmax = 20000*env.dt


    # controller_obj = Controller(env.dt,shape_adapter_obj)

    env.reset()

    while env.t < Tmax : 

        env.step()

       
        env.render_only_scatter(env.t)

    plt.ioff()

if __name__ == "__main__":
    main()
    

