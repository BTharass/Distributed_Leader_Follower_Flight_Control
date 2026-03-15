import numpy as np
import csv 

from controller import control_inputs
# from kalman_filter_final import KF
# from kalman_filter_matlab_CV_TOOLBOX import KF

from scipy.integrate import solve_ivp
from scipy.spatial import cKDTree

import matplotlib.pyplot as plt
import matplotlib.patches as patches

import matlab.engine

class GuardianEnv:
    #intha dt is called samplong period and it has to come from some inout fiel or something 
    def __init__(self, dt=0.01, num_followers=9):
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
        self.l_i = 2
        self.leader_state = self.initial_states[0]

        self.pos_states = [state[0:3] for state in self.initial_states]

        self.controller_obj = control_inputs(self)
    
        # self.eng = matlab.engine.start_matlab()
        # self.eng.kf_init(nargout=0)
        # Parameters from paper
        # self.alpha = -0.1
        # self.beta = 10
        # self.r1 = 0.9
        # self.rc = 0.1


    def get_neighbor_indices(self, radius):
        # points = [state[0:3] for state in self.current_states]
        points = self.pos_states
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
    

    def system_ode(self, t, state_i):
        # state = [x y z theta phi omega v]
        print(state_i)
        pos = state_i[0:3]
        
        theta,phi = state_i[3:5]

        omega = state_i[5]

        q_i = np.array([[state_i[6],state_i[5]*self.l_i]]).T

        q_1 = np.array([[self.leader_state[6],self.leader_state[5]*self.l_i]]).T


        
        # Initialize state_dot
        state_dot = np.zeros((7,1))

        t_i = [[np.cos(phi)*np.cos(theta)],
                [np.sin(phi)],
                [np.cos(phi)*np.sin(theta)]] 
        
        n_i = [[-np.cos(phi)*np.sin(theta)],
                [0.0],
                [np.cos(phi)*np.cos(theta)]]
        
        H_i = np.hstack([t_i , n_i]).T
        print("the shpe of the h_i is",H_i.shape)
        print("the shpe of the h_i is",q_i.shape)

        # to_be_filled : control inputs from here only you should call 
        a,b,c = self.controller_obj.compute(state_i,t_i,n_i)
        a,b,c = [0,0,0]
        #========================================================================
        # TODO: Calculate the state derivatives and store them to state_dot[0:12]
        #========================================================================

        #ODE MATRIX-I 
        print("hkjkjnbjbj",H_i.T .shape)
        print("hkjkjnbjbj",q_i .shape)
        state_dot[0:3,] = H_i.T @ q_i

        #ODE MATRIX-II
        state_dot[5:,] = np.array([[b/self.l_i,a]]).T

        #ODE MATRIX-III
        state_dot[4,] = c

        #ODE MATRIX-IV
        state_dot[3,] = omega 


        #changing the state_dot from 7x1 to a list 
        state_dot = state_dot.T.tolist()[0] # i have done some beating around the bush

        print(state_dot)

        return state_dot 
    

    def update_integral(self, idx, state):
        # state = [x y z theta phi omega v]
        print(state)
       
        
        theta,phi = state[3:5]

    

   

        q_1 = np.array([[self.leader_state[6],self.leader_state[5]*self.l_i]]).T


        
        t_i = [[np.cos(phi)*np.cos(theta)],
                [np.sin(phi)],
                [np.cos(phi)*np.sin(theta)]] 
        
        n_i = [[-np.cos(phi)*np.sin(theta)],
                [0.0],
                [np.cos(phi)*np.cos(theta)]]
        
        H_i = np.hstack([t_i , n_i]).T

        return bool(0 in self.neighbor_indices[idx]) * H_i.T @ q_1 * 0.1
    
    def p_cap(self,idx) : 
        
        p_cap = np.array(self.states_of_this_timestep[idx][0:3]).reshape(3,1) - self.integrals[idx] # note : the integral update aaitu than solver kulla poguth so this guy (self.integrals[idx]) is correct 



        return p_cap 


    def del_potential(self,idx_i,idx_j) : 
        a = 625 
        b = 1
        D = 30 
        R_star = 0.52

        p_cap_ij = self.p_cap(idx_i) - self.p_cap(idx_j)# to be written properly 

        r = np.linalg.norm(p_cap_ij)

        term_1 = b/((np.linalg.norm(p_cap_ij)**2)-(4*R_star**2))
        term_2 = a*(np.log((4*D**2)-(p_cap_ij)**2))

        dv_div_dr = (b*2*r)/((r**2-4*R_star**2)**2)  + (2*a*r)/(4*D**2 - r**2)

        del_v = dv_div_dr * (p_cap_ij/r)

        



        return del_v
    

    def compute(self,state_i,t_i,n_i):
        for idx_j in self.neighbor_indices[self.current_agent_idx] :
            a += -1*() - (self.del_potential(self.current_agent_idx,idx_j).T @ ) 
            b +=
            c +=  
        return [a,b,c]
        



    
    def step(self):
        # duing the start of every step lets find the neighbours 
        self.neighbor_indices = self.get_neighbor_indices(30) 
        self.states_of_this_timestep = self.current_states # the current_states is gonna chaneg insde the loop so we need this
        for i in range(0,self.num_followers+1) : 
            # 0 - leader and 1- self.num_followers - followers 

            # updating the self.integrals with the state of the curremt time_step
            self.integrals[i] += self.update_integral(i,self.current_states[i])
            self.current_agent_idx = i # cuz i cant give the inout of i to the self.systej_ode as it is inside the solve_ivp function
            """Step the vessel forward in time"""     


            sol = solve_ivp(self.system_ode, [self.t, self.t + self.dt], self.current_states[i], method='RK45')      
            # the follwoing shall be for the next timestep   
            self.current_states[i] = sol.y[:, -1]
            self.t = sol.t[-1]


            #post updating the leader state updating self.leader state for the next timestep
            if i == 0: 
                self.leader_state = self.current_states[i]

        # this time step pos_sattes becomes prev_pos_sattes for the next timestep
        self.prev_pos_states = [state[0:3] for state in self.states_of_this_timestep]
        #setting self.pos_states for the next timestep
        self.pos_states = [state[0:3] for state in self.current_states]

    def reset(self):
        """Initialize positions and velocities."""
        self.current_states = self.initial_states
        self.t = 0.0


    def generate_positions(self,num_followers, min_d=5, enclose_radius=60, max_attempts=10000):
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
            self.ax.set_xlim(-240, 240)
            self.ax.set_ylim(-2400, 240)
            self.ax.set_zlim(-240, 240)
            self.ax.set_title("Agent Positions (3D)")

        x_max, y_max, z_max = 240, 240, 240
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
            print("gjndnjjnnf",pursuer)
            self.ax.scatter(pursuer[0], pursuer[1], pursuer[2], c='b', s=15)
            self.ax.text(pursuer[0] + 1, pursuer[1] + 1, pursuer[2] + 1, f"P{i}", fontsize=8)

            # # Draw circular marker around pursuer (as a flat disk in XY plane)
            # theta = np.linspace(0, 2 * np.pi, 30)
            # r = 0.5
            # x = pursuer[0] + r * np.cos(theta)
            # y = pursuer[1] + r * np.sin(theta)
            # z = np.full_like(x, pursuer[2])  # flat circle at same Z
            # self.ax.plot(x, y, z, 'r-', linewidth=1)

        self.ax.legend()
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
    

def main():

    #creating all the required objects 
    env = GuardianEnv()
    Tmax = 20000*env.dt


    # controller_obj = Controller(env.dt,shape_adapter_obj)

    env.reset()

    while env.t < Tmax : 

        env.step()
        # print("states",str(env.val_states(env.states)))
       
        env.render_only_scatter(env.t)

    plt.ioff()

if __name__ == "__main__":
    main()
    

