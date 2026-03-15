import ast
import re
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons
from matplotlib.animation import FuncAnimation
from matplotlib.lines import Line2D


def parse_array_safe(s):
    """
    Safely parse a stringified 'array(...)' or plain Python-list structure into Python objects.
    """
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return None
    s = str(s).strip()
    s2 = re.sub(r'\barray\(', '(', s)
    try:
        return ast.literal_eval(s2)
    except Exception:
        try:
            return eval(s2, {"np": np, "__builtins__": {}})
        except Exception:
            raise ValueError(f"Could not parse state string: {s!r}")


class TrajectoryAnimator:
    """
    Animates one Leader (previously called "evader") and N Followers (previously "pursuers").

    - Leader trail is bold & prominent.
    - Followers each get a distinct color and a thin trail.
    - The input DataFrame must have 'States' where each element is [followers_list, leader_pos]
      - followers_list shape: (N,3)
      - leader_pos shape: (3,)
    """

    def __init__(self, df, window_size=30, interval=0.01, leader_color="red", follower_cmap="tab20"):
        self.df = df.copy()
        self.interval = interval
        self.leader_color = leader_color
        self.follower_cmap = follower_cmap

        if np.isscalar(window_size):
            self.window_size = np.array([window_size] * 3, dtype=float)
        else:
            self.window_size = np.array(window_size, dtype=float)

        if "States" in self.df.columns and self.df["States"].dtype == object:
            self.df["States_parsed"] = self.df["States"].apply(parse_array_safe)
        else:
            self.df["States_parsed"] = self.df["States"]

        self._extract_agent_lists()

        # follower colors from colormap
        cmap = plt.cm.get_cmap(self.follower_cmap)
        self.follower_colors = [cmap(i / max(1, self.n_followers - 1)) for i in range(self.n_followers)]

        self.idx = 0
        self.mode = "manual"
        self.running = False
        self.window_center = None

        self.fig = plt.figure(figsize=(10, 7))
        self.ax = self.fig.add_subplot(111, projection="3d")

        self._create_controls()

        self.ani = FuncAnimation(self.fig, self._update, interval=self.interval, blit=False)
        self.ani.event_source.stop()

        # Precompute unit-sphere parameter grid (low-res for speed)
        self._sphere_nu = 20
        self._sphere_nv = 10
        u = np.linspace(0, 2 * np.pi, self._sphere_nu)
        v = np.linspace(0, np.pi, self._sphere_nv)
        self._sphere_u = u
        self._sphere_v = v

    def _extract_agent_lists(self):
        followers = []
        leaders = []
        for st in self.df["States_parsed"].tolist():
            if st is None:
                continue
            try:
                raw_followers = st[0]
                raw_leader = st[1]
            except Exception:
                raise ValueError("Each 'state' entry must contain at least two elements (followers, leader).")

            foll_arr = np.array(raw_followers, dtype=float)
            foll_arr = np.atleast_2d(foll_arr)  # shape (N,3)
            lead_arr = np.array(raw_leader, dtype=float).reshape(-1)
            if lead_arr.size != 3:
                raise ValueError("Leader position must be a 3-vector.")
            followers.append(foll_arr)
            leaders.append(lead_arr)

        if len(leaders) == 0:
            raise ValueError("No valid state rows found in dataframe.")
        self.followers = followers        # list length T, each element (N,3)
        self.leaders = np.vstack(leaders) # array shape (T,3)

        # ensure follower count constant across frames
        n_list = [f.shape[0] for f in self.followers]
        if len(set(n_list)) != 1:
            raise ValueError("Number of followers must be constant across all frames. Found varying sizes: "
                             f"{set(n_list)}")
        self.n_followers = n_list[0]

        # create trajectories array for fast slicing: shape (T, N, 3)
        self.follower_trajs = np.stack(self.followers, axis=0)

        if "Time" in self.df.columns:
            self.t_vals = self.df["Time"].values[:len(leaders)]
        else:
            self.t_vals = np.arange(len(leaders))

    def _create_controls(self):
        axprev = plt.axes([0.08, 0.02, 0.12, 0.05])
        axnext = plt.axes([0.22, 0.02, 0.12, 0.05])
        axrun = plt.axes([0.36, 0.02, 0.12, 0.05])
        axradio = plt.axes([0.78, 0.02, 0.18, 0.08])

        self.btn_prev = Button(axprev, "Prev")
        self.btn_next = Button(axnext, "Next")
        self.btn_run = Button(axrun, "Play")
        self.radio_mode = RadioButtons(axradio, ("manual", "continuous"))

        self.btn_prev.on_clicked(lambda evt: self.prev_frame())
        self.btn_next.on_clicked(lambda evt: self.next_frame())
        self.btn_run.on_clicked(lambda evt: self.toggle_run())
        self.radio_mode.on_clicked(self._on_mode_change)

    def _on_mode_change(self, label):
        self.mode = label
        if label == "continuous" and not self.running:
            self.toggle_run()

    def _draw_frame(self, idx):
        ax = self.ax
        ax.clear()

        leader_pos = self.leaders[idx]               # (3,)
        follower_set = np.atleast_2d(self.followers[idx])  # (N,3)

        # Leader trail (bold)
        leader_trail = self.leaders[: idx + 1, :]  # (k,3)
        if leader_trail.shape[0] > 1:
            ax.plot(leader_trail[:, 0], leader_trail[:, 1], leader_trail[:, 2],
                    linewidth=3.6, alpha=0.95, color=self.leader_color)
        # Leader marker
        ax.scatter(leader_pos[0], leader_pos[1], leader_pos[2], s=140, color=self.leader_color, depthshade=True)
        ax.text(leader_pos[0] + 0.2, leader_pos[1] + 0.2, leader_pos[2] + 0.2, "Leader",
                fontsize=10, color=self.leader_color)

        # Followers: each has a thin trail + small marker + colored ring + translucent sphere
        u = self._sphere_u
        v = self._sphere_v
        sphere_r = 1.0
        for i in range(self.n_followers):
            color = self.follower_colors[i]
            traj = self.follower_trajs[: idx + 1, i, :]   # (k,3)
            valid_mask = ~np.isnan(traj[:, 0])
            if np.count_nonzero(valid_mask) > 1:
                seg = traj[valid_mask]
                ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], linewidth=0.9, alpha=0.6, color=color)

            p = follower_set[i]
            ax.scatter(p[0], p[1], p[2], s=45, color=color, depthshade=True)
            ax.text(p[0] + 0.12, p[1] + 0.12, p[2] + 0.12, f"F{i}", fontsize=8, color=color)

            # ring
            theta = np.linspace(0, 2 * np.pi, 60)
            r_ring = 0.45
            x_ring = p[0] + r_ring * np.cos(theta)
            y_ring = p[1] + r_ring * np.sin(theta)
            z_ring = np.full_like(x_ring, p[2])
            ax.plot(x_ring, y_ring, z_ring, linestyle="-", linewidth=0.6, color=color, alpha=0.9)

            # translucent sphere (shade)
            X = p[0] + sphere_r * np.outer(np.cos(u), np.sin(v))
            Y = p[1] + sphere_r * np.outer(np.sin(u), np.sin(v))
            Z = p[2] + sphere_r * np.outer(np.ones_like(u), np.cos(v))
            ax.plot_surface(X, Y, Z, rstride=1, cstride=1, color=color, alpha=0.12,
                            linewidth=0, antialiased=True)

        # window centering & limits
        combined = np.vstack((leader_pos.reshape(1, -1), follower_set))
        if self.window_center is None:
            self.window_center = combined.mean(axis=0)

        half = self.window_size / 2
        lower = self.window_center - half
        upper = self.window_center + half

        outside = np.any((combined < lower) | (combined > upper), axis=1)
        if np.any(outside):
            minp = combined.min(axis=0)
            maxp = combined.max(axis=0)
            self.window_center = 0.5 * (minp + maxp)

        cx, cy, cz = self.window_center
        wx, wy, wz = self.window_size / 2
        ax.set_xlim(cx - wx, cx + wx)
        ax.set_ylim(cy - wy, cy + wy)
        ax.set_zlim(cz - wz, cz + wz)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title(f"3D Trajectory — step {idx} / {len(self.leaders)-1}")

        # Legend: Leader and Followers
        handles = []
        leader_proxy = Line2D([0], [0], marker='o', color='w', label='Leader',
                              markerfacecolor=self.leader_color, markersize=9)
        follower_proxy = Line2D([0], [0], marker='o', color='w', label='Followers',
                                markerfacecolor='gray', markersize=8)
        handles.extend([leader_proxy, follower_proxy])
        ax.legend(handles, ["Leader", "Followers"], loc="upper right")

    def next_frame(self):
        self.idx = min(self.idx + 1, len(self.leaders) - 1)
        self._draw_frame(self.idx)
        plt.draw()

    def prev_frame(self):
        self.idx = max(self.idx - 1, 0)
        self._draw_frame(self.idx)
        plt.draw()

    def toggle_run(self):
        if not self.running:
            self.running = True
            self.mode = "continuous"
            self.ani.event_source.start()
            self.btn_run.label.set_text("Pause")
        else:
            self.running = False
            self.mode = "manual"
            self.ani.event_source.stop()
            self.btn_run.label.set_text("Play")

    def _update(self, frame):
        if self.mode == "continuous":
            self.idx = (self.idx + 1) % len(self.leaders)
            self._draw_frame(self.idx)
        return []

    def show(self):
        self._draw_frame(self.idx)
        plt.show()


def load_df(path="Time_frame.csv"):
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        print(f"CSV file not found at {path}. Exiting.", file=sys.stderr)
        raise
    return df


if __name__ == "__main__":
    df = load_df("Time_frame.csv")
    # leader_color controls bold leader color; follower_cmap assigns colors to followers
    anim = TrajectoryAnimator(df, window_size=30, interval=60, leader_color="red", follower_cmap="tab20")
    anim.show()
