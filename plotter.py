import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons
from matplotlib.animation import FuncAnimation


# ===============================
# --- CONFIG FLAGS ---
# ===============================
PLOT_CONTROLS = True  # Plot control functions u1, u2
PLOT_CONSTRAINTS = True  # Plot constraint function g
PLOT_3D_TRAJECTORY = True# Plot 3D trajectory + control vectors

# ===============================
# --- LOAD AND PARSE DATA ---
# ===============================
df = pd.read_csv("Time_frame.csv")

def parse_array(s):
    """Safely parse stringified array-like fields"""
    s_safe = re.sub(r'\barray\(', 'np.array(', s)
    lst = eval(s_safe, {"np": np})
    return lst
df["States"] = df["States"].apply(parse_array)


t= df["Time"].values


# ===============================
# --- EXTRACT STATE & CONTROL DATA ---
# ===============================
positions = []


for state in df["States"]:
    if state is not None:
        # The first element in "States" appears to be 3x3 matrix of position-related data
        pos = np.array(state[0])  # first array = positions
        positions.append(pos)


positions = np.array(positions).reshape(-1, 3)






# ===============================
# --- 3D TRAJECTORY PLOT ---
# ===============================
if PLOT_3D_TRAJECTORY:
    window_size = 30
    window_size = np.array([window_size,window_size,window_size]) 
    window_center = None
    poses = df["States"]
    pursuer=list() 
    evader=list() 
    print(poses[0][1])
    for i in poses: 
        pursuer.append(i[0]) 
        evader.append(i[1])

    # --- Global animation state ---
    t = 0
    mode = "manual"
    running = False
    ani = None

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    def plot_frame(t,evader,pursuer):
        """Draw one frame of the simulation."""
        ax.clear()
        e = evader[t-1]
        pset = pursuer[t-1]

        # Plot evader
        ax.scatter(e[0], e[1], e[2], c='r', s=20, label='Evader')

        # Plot pursuers
        for i, p in enumerate(pset):
            ax.scatter(p[0], p[1], p[2], c='b', s=20)
            ax.text(p[0] + 0.2, p[1] + 0.2, p[2] + 0.2, f"P{i}", fontsize=8)

            # Circle marker
            theta = np.linspace(0, 2 * np.pi, 30)
            r = 0.5
            x = p[0] + r * np.cos(theta)
            y = p[1] + r * np.sin(theta)
            z = np.full_like(x, p[2])
            ax.plot(x, y, z, 'r-', linewidth=1)

        print("kkakndjnskd jk",e.shape)
        print("sjfnvknsfkj nv",pset.shape)

        ppppppp = np.vstack((e.T,pset))

        print(ppppppp.shape)

        print()

        window_center = ppppppp[:, :3].mean(axis=0) 

        half_window = window_size / 2

        lower = window_center - half_window
        upper =     window_center + half_window

        outside = np.any((ppppppp < lower) | (ppppppp > upper), axis=1)

        if np.any(outside):
            min_pos = ppppppp.min(axis=0)
            max_pos = ppppppp.max(axis=0)

            window_center = 0.5 * (min_pos + max_pos)


        cx, cy, cz = window_center
        wx, wy, wz = window_size / 2

        print(window_center)


        ax.set_xlim(cx - wx, cx + wx)
        ax.set_ylim(cy - wy, cy + wy)
        ax.set_zlim(cz - wz, cz + wz)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title(f"3D Trajectory at t_step = {t+1}")
        ax.legend()
        plt.draw()

    def next_frame(event=None):
        global t
        t = (t + 1) % len(evader)
        plot_frame(t,evader,pursuer)

    def prev_frame(event=None):
        global t
        t = (t - 1) % len(evader)
        plot_frame(t,evader,pursuer)

    def toggle_mode(label):
        global mode
        mode = label
        print(f"Mode changed to {mode}")

    def toggle_run(event):
        global running, ani, mode
        running = not running
        if running:
            mode = "continuous"  # <---- ensure we’re animating
            ani.event_source.start()
            btn_run.label.set_text("Pause")
        else:
            ani.event_source.stop()
            btn_run.label.set_text("Play")
            
    def update(frame):
        global t
        if mode == "continuous":
            t = (t + 1) % len(evader)
            plot_frame(t,evader,pursuer)
        return []

    # --- Create buttons and controls ---
    axprev = plt.axes([0.1, 0.05, 0.1, 0.05])
    axnext = plt.axes([0.21, 0.05, 0.1, 0.05])
    axrun  = plt.axes([0.32, 0.05, 0.1, 0.05])
    axradio = plt.axes([0.75, 0.05, 0.15, 0.1])

    btn_prev = Button(axprev, 'Prev')
    btn_next = Button(axnext, 'Next')
    btn_run  = Button(axrun, 'Play')
    radio_mode = RadioButtons(axradio, ('manual', 'continuous'))

    btn_prev.on_clicked(prev_frame)
    btn_next.on_clicked(next_frame)
    btn_run.on_clicked(toggle_run)
    radio_mode.on_clicked(toggle_mode)

    # Initialize first frame
    plot_frame(t,evader,pursuer)

    # --- Setup animation loop ---
    ani = FuncAnimation(fig, update, interval=50, blit=False,cache_frame_data=False)
    ani.event_source.stop()  # start paused

    plt.show()