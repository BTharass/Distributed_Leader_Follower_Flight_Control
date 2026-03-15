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



class GuardianEnv:
    #intha dt is called samplong period and it has to come from some inout fiel or something 
    def __init__(self, dt=0.1, num_followers=8):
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
        self.initial_states = self.generate_positions_fibonacci(num_followers)
        print("chek pro hill top",self.initial_states)

        self.l_i = 1

        self.pos_states = [state[0:3] for state in self.initial_states]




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

        clean_indices[0].append(0)

        

        return clean_indices
    
    def check_followers_connected(self,nested_list):
        """
        Checks if all nodes are connected to node 0 (Leader) in an undirected graph.
        Handles implied bidirectional connections (if A lists B, B is connected to A).
        """
        if not nested_list:
            return False
            
        num_nodes = len(nested_list)
        
        # 1. Build a symmetric adjacency map to guarantee two-way connections
        #    (If 0 lists 1, we ensure 0 and 1 are linked in both directions)
        adj_graph = {i: set() for i in range(num_nodes)}
        for u, neighbors in enumerate(nested_list):
            for v in neighbors:
                if 0 <= v < num_nodes: # Basic safety check
                    adj_graph[u].add(v)
                    adj_graph[v].add(u) 

        # 2. BFS Traversal starting from Leader (0)
        visited = set()
        queue = [0]
        visited.add(0)
        
        while queue:
            current = queue.pop(0)
            for neighbor in adj_graph[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        
        # 3. Check if we found everyone
        all_connected = len(visited) == num_nodes
        
        if not all_connected:
            print(f"Missing followers: {set(range(num_nodes)) - visited}")
            
        return all_connected



   
    # Output will be True because 0-1-2 are linked 2-ways.

    def system_ode(self, t, states):
        # state = [x y z theta phi omega v p_star]
        #linger : state sariya varutha nu 

        x_dot,y_dot,z_dot = 10 * (0.0312*4) * np.cos((0.0312*4) * t), (0.0624*4), 10 * (0.0624*4) * np.cos((0.0624*4) * t)

        states = list(states)


       
        states = [states[i:i+10] for i in range(0, len(states), 10)]

        #contaminate the leader states 
        x = 10*np.sin((0.0312*4)*self.t)
        y = 2*(0.0312*4)*self.t
        z = 10*np.sin((0.0312*4)*2*self.t)

        theta_leader = states[0][3]

        states[0][:3] = x,y,z
        states[0][4] = np.arctan(y_dot/((x_dot*np.cos(theta_leader))+z_dot*np.sin(theta_leader)))
        phi_leader = states[0][4]
        states[0][5] = ((z_dot*np.cos(theta_leader))-(x_dot*np.sin(theta_leader)))/(self.l_i*np.cos(phi_leader))
        states[0][6] = ((x_dot*np.cos(theta_leader))+z_dot*np.sin(theta_leader))/np.cos(phi_leader)


  


        state_dot_collective = []
        poses = [state[0:3] for state in states]

        neighbor_indices = self.get_neighbor_indices(poses,15)
        # print("hopefully owrks",neighbor_indices)print
        
        # thetas phis omegas is correvt
        thetas,phis = [[state[3] for state in states],[state[4]  for state in states]]

        # print("thehehheehhe",thetas)

        omegas = [state[5] for state in states]

        for i in range(0,self.num_followers+1) : 

            #theta phi omega anol is correvt 
            theta, phi = thetas[i],phis[i]
            omega = omegas[i]
            # print("sekking1",thetas)
            # print("sekking2",omegas)
            # print("sekking3",phis)

            # is correvt 
            q_i = np.array([[states[i][6],states[i][5]*self.l_i]]).T

            q_1 = np.array([[states[0][6],states[0][5]*self.l_i]]).T # state[0] is the state of the leader


            
            # Initialize state_dot
            state_dot = np.zeros((10,1))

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
            a,b,c = self.compute_const_control_input(states,i,neighbor_indices)

            # print("qwertyuioytprewqwoertiyuireowqp",a,b,c)

            #jumping to see if the control inputs are correct 
            # a,b,c = self.control_inputs[i]

            if type(a) not in [int,float] : 
                a = float(a[0][0])
                b = float(b[0][0])

            # a,b,c = [0,0,0]
            #========================================================================
            # TODO: Calculate the state derivatives and store them to state_dot[0:12]
            #========================================================================
            if i!=0 : 
                #ODE MATRIX-I 
                state_dot[0:3,] = H_i.T @ q_i # correct 

                #ODE MATRIX-II
                hhhhhhhbbbbbhhhh = np.array([[b/self.l_i,a]]).T
                state_dot[5:7,] = hhhhhhhbbbbbhhhh

                #ODE MATRIX-III
                state_dot[4,] = c

                # [x y z theta phi omega v x_star y_star z_star]

                #ODE MATRIX-IV
                state_dot[3,] = omega 

                #ODE MATRIX-V
                state_dot[7:,] = bool(0 in neighbor_indices[i]) * H_i.T @ q_1


                #changing the state_dot from 10x1 to a list 
                state_dot = state_dot.T.tolist()[0] # i have done some beating around the bush


            else : 
                # [x y z theta phi omega v p_star]
                state_dot = [0,0,0,0,0,0,0,0,0,0]
                x_dot,y_dot,z_dot = 10 * (0.0312*4) * np.cos((0.0312*4) * t), (0.0624*4), 10 * (0.0624*4) * np.cos((0.0624*4) * t)
                state_dot[0:3] = x_dot, y_dot, z_dot
                state_dot[3] = ((z_dot*np.cos(theta))-(x_dot*np.sin(theta)))/(self.l_i*np.cos(phi))

            state_dot_collective+=state_dot


        return state_dot_collective
    
    def p_cap(self,idx,states) : 
        
        p_cap = np.array(states[idx][0:3]).reshape(3,1) - np.array(states[idx][7:]).reshape(3,1) # note : the integral update aaitu than solver kulla poguth so this guy (self.integrals[idx]) is correct 

        return p_cap 


    def del_potential(self,idx_i,idx_j,states) : 
        a = 18
        b = 3
        D = 30
        R_star = 0.5

        #this is correct 
        p_cap_ij = self.p_cap(idx_i,states)-self.p_cap(idx_j,states)# to be written properly 

        r = np.linalg.norm(p_cap_ij)

        # term_1 = b/((np.linalg.norm(p_cap_ij)**2)-(4*R_star**2))
        # term_2 = a*(np.log((4*D**2)-(p_cap_ij)**2))

        #checked correct only 
        dv_div_dr = ((-1*b*2*r)/(((r**2)-(4*R_star**2))**2))  + ((2*a*r)/((4*D**2) - (r**2)))

        del_v = dv_div_dr * (p_cap_ij/r)

        



        return del_v
    
    def theta_cap(self,idx,neighbor_indices,states) : 
        return states[idx][3] - (bool(0 in neighbor_indices[idx]) * states[0][3])
    
    def phi_cap(self,idx,neighbor_indices,states) : 
        return states[idx][4] - (bool(0 in neighbor_indices[idx]) * states[0][4])

    def p_cap_dot(self,states,i,neighbor_indices) : 
                    # is correvt 


        theta,phi = states[i][3:5]

        #is correvt 
        t_i = [[np.cos(phi)*np.cos(theta)],
                [np.sin(phi)],
                [np.cos(phi)*np.sin(theta)]] 
        
        #is correvt
        n_i = [[-np.cos(phi)*np.sin(theta)],
                [0.0],
                [np.cos(phi)*np.cos(theta)]]
        
        #H_i is correvt 
        H_i = np.hstack([t_i , n_i]).T

        q_i = np.array([[states[i][6],states[i][5]*self.l_i]]).T

        q_1 = np.array([[states[0][6],states[0][5]*self.l_i]]).T # state[0] is the state of the leader

        return (H_i.T @ q_i) - (bool(0 in neighbor_indices[i]) * H_i.T @ q_1)

    def compute_const_control_input(self,states,idx_i,neighbor_indices):

        # state = [x y z theta phi omega v x_star y_star z_star] 

        states

        #linger : i assume this is correct 
        
        theta,phi = states[idx_i][3:5]

        #is correvt 
        t_i = [[np.cos(phi)*np.cos(theta)],
                [np.sin(phi)],
                [np.cos(phi)*np.sin(theta)]] 
        
        #is correvt
        n_i = [[-np.cos(phi)*np.sin(theta)],
                [0.0],
                [np.cos(phi)*np.cos(theta)]]
        
        #H_i is correvt 
        #really ? linger check if this H_i is properly correct
        H_i = np.hstack([t_i , n_i]).T
        
        a,b,c = 0,0,0

        if idx_i!=0 : 
            # neighbor indices is correvt 
            # print("bdkhssssssssssssssssssssssssssssssss")
            for idx_j in neighbor_indices[idx_i] :

                
                # print(idx_j)

                p_i_cap_dot = self.p_cap_dot(states,idx_i,neighbor_indices)
                p_j_cap_dot = self.p_cap_dot(states,idx_j,neighbor_indices)
                
                a += (-1*(((p_i_cap_dot.T)-
                          
                         (p_j_cap_dot.T))@t_i) 

                         - (self.del_potential(idx_i,idx_j,states).T @ t_i) )
                
                # print((((p_i_cap_dot.T)-(p_j_cap_dot.T))@t_i) )

                
                b += (-self.l_i*(self.theta_cap(idx_i,neighbor_indices,states)-self.theta_cap(idx_j,neighbor_indices,states)) 
                      
                      - (((p_i_cap_dot.T)
                          -(p_j_cap_dot.T))@n_i)

                          -(self.del_potential(idx_i,idx_j,states).T @ n_i) )
   

                c +=  -1 * (self.phi_cap(idx_i,neighbor_indices,states) - self.phi_cap(idx_j,neighbor_indices,states))
                
                # print(f"a value for the sake of {idx_i} oda {idx_j}",c)
            # print("bdkhssssssssssssssssssssssssssssssss")
        else : 
            # if 0 <= self.t % 20 < 5 : 
            #     a = 0.1
            #     b = 0.01    
            #     c = 0
            # elif 5 <= self.t % 20 < 10: 
            #     a = 0.5
            #     b = 0.04  
            #     c = 0
            # if 10 <= self.t % 20 < 15 : 
            #     a = 0
            #     b = 0.05  
            #     c = 0
            # if 15 <= self.t % 20 < 20 : 
            #     a = 0.3
            #     b = 0.01    
            #     c = 0


            a = 0
            b = 0    
            c = 0

        return [a,b,c]
    
    def step(self):
        # duing the start of every step lets find the neighbors 
        poses = [state[0:3] for state in self.current_states]

        neighbors_list = self.get_neighbor_indices(poses,15)

        print("hope fully works",neighbors_list)
        print(f"All connected: {self.check_followers_connected(neighbors_list)}") 
        self.states_of_this_timestep = self.current_states # the current_states is gonna chaneg insde the loop so we need this

        print("###############")
        print("leaderrrrrrrrr",self.current_states[0][3:7])
        print("follower******",self.current_states[1][3:7])
        print("follower******",self.current_states[2][3:7])
        print("follower******",self.current_states[3][3:7])
        # print("follower******",self.current_states[4][3:7])
        # print("follower******",self.current_states[5][3:7])
        # print("follower******",self.current_states[6][3:7])
        print("#################")

        # [x y z theta phi omega v p_star]

        #good to go 
        long_current_state_list = [i for current_states in self.current_states for i in current_states]
        
        long_current_state_list_wihtout_domain_normalization = [i for current_states in self.current_states_without_theta_domain_normalization for i in current_states]
        print("theta checking",[state[3] for state in self.current_states_without_theta_domain_normalization])
        # print("check_my_god",long_current_state_list)
     
        ################getting the control inputs for this timestep############################# 
        # self.control_inputs = []   

        # for i in range(self.num_followers+1) : 
        #         self.control_inputs.append(self.compute_const_control_input(idx_i=i)) 
        ########################################################################################
        ######rk45 method
        sol = solve_ivp(self.system_ode, [self.t, self.t + self.dt],long_current_state_list_wihtout_domain_normalization, method='RK45') 
                    # the follwoing shall be for the next timestep   
        next_timestep_states_long_list = sol.y[:, -1]
        self.t = sol.t[-1]
        #################

        #########################################euler######################################################
        # state_dot = self.system_ode(t=0.1,states=long_current_state_list)

        # next_timestep_states_long_list = np.array(long_current_state_list)+ self.dt * np.array(state_dot)

        # next_timestep_states_long_list = next_timestep_states_long_list.tolist()
        ####################################################################################################





        # from long list back to nested list 
        self.current_states = [next_timestep_states_long_list[i:i+10] for i in range(0, len(next_timestep_states_long_list), 10)]

        states=self.current_states
        t=self.t

        #purfy the leader states from the conamiated 
        x_dot,y_dot,z_dot = 10 * (0.0312*4) * np.cos((0.0312*4) * t), (0.0624*4), 10 * (0.0624*4) * np.cos((0.0624*4) * t)
        x = 10*np.sin((0.0312*4) * self.t)
        y = 2*(0.0312*4)*self.t
        z = 10*np.sin((0.0312*4) *2*self.t)

        theta_leader = states[0][3]

        self.current_states[0][:3] = x,y,z
        self.current_states[0][4] = np.arctan(y_dot/((x_dot*np.cos(theta_leader))+z_dot*np.sin(theta_leader)))
        phi_leader = states[0][4]
        self.current_states[0][5] = ((z_dot*np.cos(theta_leader))-(x_dot*np.sin(theta_leader)))/(self.l_i*np.cos(phi_leader))
        self.current_states[0][6] = ((x_dot*np.cos(theta_leader))+z_dot*np.sin(theta_leader))/np.cos(phi_leader)

        self.current_states_without_theta_domain_normalization = self.current_states.copy() # ippo than fresh ah yerengirukku innimeh than normalize pnnanum -pi,pi ku



        # self.current_states_without_theta_domain_normalization = self.current_states

        # for i in range(len(self.current_states)) : 
        #     angle = self.current_states[i][3]
        #     self.current_states[i][3] = (angle + np.pi) % (2 * np.pi) - np.pi


     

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
        self.current_states_without_theta_domain_normalization = self.initial_states
        self.t = 0.0


    def generate_positions(self,num_followers, min_d=1, enclose_radius=2   , max_attempts=10000):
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
        for i in range(total_agents):
            # Create array of shape (6,)
            agent_array = np.zeros(10)
            
            # if i == 0 : 
            #         agent_array[5] = 5.23333333333/8
            #         agent_array[4] = 3.14/10
            #         agent_array[6] = 0.5

            # elif i == 1 : 
            #         agent_array[5] = 5.23333333333/8
            #         agent_array[4] = 3.14/3
            #         agent_array[6] = 1.8
            # Assign x, y, z to the first 3 terms
            agent_array[:3] = valid_positions[i]

            agent_array[3] = 1.0
            agent_array[5] = 3.14 /10
            agent_array[4] = 3.14 / 6
            agent_array[6] = 4*3.14/10

            agent_list.append(agent_array.tolist()) # now it is going to be of the shape [[x-0 y-1 z-2 theta-3 phi-4 omega-5 v-6 p_star-7],[x y z theta phi omega v p_star],[x y z theta phi omega v p_star]]
            
        return agent_list# agent_integral_list is just gonna be [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]

    def generate_positions_fibonacci(self, num_followers, enclose_radius=3):
        """
        Generates positions with the Leader at the center and followers 
        distributed evenly on the spherical surface using a Fibonacci Lattice.
        
        Args:
            num_followers (int): Number of followers (surrounding the leader).
            enclose_radius (float): The distance of the followers from the leader.
            
        Returns:
            list: A list of numpy arrays, each shape (10,).
        """
        total_agents = num_followers + 1
        agent_list = []

        # The Golden Angle approx = 2.39996323 radians
        golden_angle = np.pi * (3 - np.sqrt(5))

        for i in range(total_agents):
            # Initialize the 10-element array as per your specific format
            agent_array = np.zeros(10)
            
            # --- LOGIC FOR POSITIONS ---
            if i == 0:
                # [x-0 y-1 z-2 theta-3 phi-4 omega-5 v-6 p_star-7]
                # 1. THE LEADER
                # Leader stays at absolute center (0, 0, 0)
                x, y, z = 0.0, 0.0, 0.0

                agent_array[3] = 0.0
                agent_array[5] = 6.26
                agent_array[4] = 0.089
                agent_array[6] = 0.7
                

                
            else:
                # 2. THE FOLLOWERS
                # We calculate points based on the index to create the spiral
                # We use (i - 1) because i=0 is the leader, so we want followers to start at index 0 for math
                follower_index = i - 1 
                
                # y goes from 1 to -1
                y_pos = 1 - (follower_index / float(num_followers - 1)) * 2 
                
                # Radius at this specific y height (pythagoras)
                radius_at_y = np.sqrt(1 - y_pos * y_pos)
                
                theta = golden_angle * follower_index

                x_pos = np.cos(theta) * radius_at_y
                z_pos = np.sin(theta) * radius_at_y
                
                # Scale unit sphere by your requested radius
                x = x_pos * enclose_radius
                y = y_pos * enclose_radius
                z = z_pos * enclose_radius

                agent_array[3] = 1.0
                agent_array[5] = 3.14 /10
                agent_array[4] = 3.14 / 6
                agent_array[6] = 4*3.14/10


            # --- ASSIGNMENT ---
            # Assign position to first 3 elements
            agent_array[0] = x
            agent_array[1] = y
            agent_array[2] = z
            
            agent_list.append(agent_array.tolist())

        return agent_list

    def render_only_scatter(self,k, mode="rgb_array"):
        """Render agent positions in a 3D scatter plot."""
        window_size = 12
        self.window_size = np.array([window_size,window_size,window_size])  # Δx, Δy, Δz
        if not hasattr(self, "window_center"):
            states = np.array(self.current_states)
            self.window_center = states[:, :3].mean(axis=0)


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

        states = np.array(self.current_states)
        positions = states[:, :3]

        half_window = self.window_size / 2

        lower = self.window_center - half_window
        upper = self.window_center + half_window

        outside = np.any((positions < lower) | (positions > upper), axis=1)

        if np.any(outside):
            min_pos = positions.min(axis=0)
            max_pos = positions.max(axis=0)

            self.window_center = 0.5 * (min_pos + max_pos)


        cx, cy, cz = self.window_center
        wx, wy, wz = self.window_size / 2






        # highest_diff = max(max([abs(state[i])+10 for state in self.current_states]) - min([abs(state[i])+10 for state in self.current_states]) for i in range(len(self.current_states))) + 20
        # max_plot = [max([abs(state[0])+10 for state in self.current_states]),max([abs(state[1])+10 for state in self.current_states]), max([abs(state[2])+10 for state in self.current_states])]
        # print([max([abs(state[0])+10 for state in self.current_states]),max([abs(state[1])+10 for state in self.current_states]), max([abs(state[2])+10 for state in self.current_states])])
        # x_max, y_max, z_max = max_plot
        # print("kkkkkkkklllllllllllllllo;ppppppppppppppp",[abs(state[0])+10 for state in self.current_states])
        self.ax.clear()
        self.ax.set_xlim(cx - wx, cx + wx)
        self.ax.set_ylim(cy - wy, cy + wy)
        self.ax.set_zlim(cz - wz, cz + wz)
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
    

    def val_states_new(self):

        states = self.current_states
        pos_nested_list = [np.array(state[:3]).reshape(3,1) for state in states[1:]]

        # pursuer_pose = np.hstack([states[0][:3,:],states[1][:3,:],states[2][:3,:]]).T   # (x, y, z) for pursuers
        follower_poses = np.hstack(pos_nested_list).T
        evader_pose = np.array(states[0][:3]).reshape(3,1)    # (x, y, z) for evader
        # return [pursuer_pose,evader_pose]
        return [follower_poses,evader_pose]
    

def main():
    dat=open("Time_frame.csv","w",newline="")
    writer=csv.writer(dat)
    writer.writerow(["Time","States"])#Dimension state 3*2 first 2 then third one is 1*2

    #creating all the required objects 
    env = GuardianEnv()
    Tmax = 20000*env.dt


    # controller_obj = Controller(env.dt,shape_adapter_obj)

    env.reset()

    while env.t < Tmax : 

        env.step()

        data=[env.t,str(env.val_states_new())]
        writer.writerow(data)
        env.render_only_scatter(env.t)

    plt.ioff()

if __name__ == "__main__":
    main()
    

