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
    Handles parsing of the dataframe and animating a 3D visualization of pursuers + evader.
    """

    def __init__(self, df, window_size=30, interval=5):
        self.df = df.copy()
        self.interval = interval

        if np.isscalar(window_size):
            self.window_size = np.array([window_size] * 3, dtype=float)
        else:
            self.window_size = np.array(window_size, dtype=float)

        if "States" in self.df.columns and self.df["States"].dtype == object:
            self.df["States_parsed"] = self.df["States"].apply(parse_array_safe)
        else:
            self.df["States_parsed"] = self.df["States"]

        self._extract_agent_lists()

        self.idx = 0
        self.mode = "manual"
        self.running = False
        self.window_center = None

        self.fig = plt.figure(figsize=(8, 6))
        self.ax = self.fig.add_subplot(111, projection="3d")

        self._create_controls()

        self.ani = FuncAnimation(self.fig, self._update, interval=self.interval, blit=False)
        self.ani.event_source.stop()

        # Precompute unit-sphere parameter grid (low-res for speed; adjust nu/nv to change quality)
        self._sphere_nu = 20
        self._sphere_nv = 10
        u = np.linspace(0, 2 * np.pi, self._sphere_nu)
        v = np.linspace(0, np.pi, self._sphere_nv)
        # store to reuse for each sphere (we will translate & scale)
        self._sphere_u = u
        self._sphere_v = v

    def _extract_agent_lists(self):
        pursuers = []
        evaders = []
        for st in self.df["States_parsed"].tolist():
            if st is None:
                continue
            try:
                raw_purs = st[0]
                raw_ev = st[1]
            except Exception:
                raise ValueError("Each 'state' entry must contain at least two elements (pursuers, evader).")

            purs_arr = np.array(raw_purs, dtype=float)
            purs_arr = np.atleast_2d(purs_arr)
            ev_arr = np.array(raw_ev, dtype=float).reshape(-1)
            if ev_arr.size != 3:
                raise ValueError("Evader position must be a 3-vector.")
            pursuers.append(purs_arr)
            evaders.append(ev_arr)

        if len(evaders) == 0:
            raise ValueError("No valid state rows found in dataframe.")
        self.pursuers = pursuers
        self.evaders = evaders
        if "Time" in self.df.columns:
            self.t_vals = self.df["Time"].values[:len(evaders)]
        else:
            self.t_vals = np.arange(len(evaders))

    def _create_controls(self):
        axprev = plt.axes([0.1, 0.02, 0.12, 0.05])
        axnext = plt.axes([0.24, 0.02, 0.12, 0.05])
        axrun = plt.axes([0.38, 0.02, 0.12, 0.05])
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

        e = self.evaders[idx]               # evader position (3,)
        pset = self.pursuers[idx]          # pursuers positions (N,3)
        pset = np.atleast_2d(pset)

        # Evader trail
        trail = np.vstack(self.evaders[: idx + 1])
        if trail.shape[0] > 1:
            trail_line, = ax.plot(trail[:, 0], trail[:, 1], trail[:, 2], linewidth=1, alpha=0.6, color='red')
        else:
            trail_line = None

        # Evader marker (red)
        ev_sc = ax.scatter(e[0], e[1], e[2], s=80, color='red', depthshade=True)
        ev_label = ax.text(e[0] + 0.15, e[1] + 0.15, e[2] + 0.15, "Evader", fontsize=9, color='red')

        # Pursuers: blue markers + translucent sphere (radius=1)
        purs_handles = []
        sphere_r = 1.0
        # sphere parameter arrays
        u = self._sphere_u
        v = self._sphere_v
        for i, p in enumerate(pset):
            # blue marker
            sc = ax.scatter(p[0], p[1], p[2], s=40, color='blue', depthshade=True)
            txt = ax.text(p[0] + 0.15, p[1] + 0.15, p[2] + 0.15, f"P{i}", fontsize=8, color='blue')

            # circular ring at constant z (also blue)
            theta = np.linspace(0, 2 * np.pi, 60)
            r_ring = 0.5
            x_ring = p[0] + r_ring * np.cos(theta)
            y_ring = p[1] + r_ring * np.sin(theta)
            z_ring = np.full_like(x_ring, p[2])
            ring, = ax.plot(x_ring, y_ring, z_ring, linestyle="-", linewidth=0.8, color='blue', alpha=0.9)

            # translucent sphere (shade) centered at p with radius sphere_r
            # low-res mesh to keep animation reasonably fast
            X = p[0] + sphere_r * np.outer(np.cos(u), np.sin(v))
            Y = p[1] + sphere_r * np.outer(np.sin(u), np.sin(v))
            Z = p[2] + sphere_r * np.outer(np.ones_like(u), np.cos(v))
            # draw surface with low alpha so it looks like a "shade"
            ax.plot_surface(X, Y, Z, rstride=1, cstride=1, color='blue', alpha=0.12, linewidth=0, antialiased=True)

            purs_handles.append((sc, txt, ring))

        # window centering & limits (unchanged)
        combined = np.vstack((e.reshape(1, -1), pset))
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
        ax.set_title(f"3D Trajectory — step {idx} / {len(self.evaders)-1}")

        # Legend: use proxy artists to get clear labels & colors
        handles = []
        labels = []
        if trail_line is not None:
            handles.append(trail_line); labels.append("Evader trail")
        # proxies
        ev_proxy = Line2D([0], [0], marker='o', color='w', label='Evader',
                          markerfacecolor='red', markersize=8)
        purs_proxy = Line2D([0], [0], marker='o', color='w', label='Pursuer(s)',
                            markerfacecolor='blue', markersize=8)
        handles.append(ev_proxy); labels.append("Evader")
        handles.append(purs_proxy); labels.append("Pursuer(s)")
        ax.legend(handles, labels, loc="upper right")

    def next_frame(self):
        self.idx = min(self.idx + 1, len(self.evaders) - 1)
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
            self.idx = (self.idx + 1) % len(self.evaders)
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
    anim = TrajectoryAnimator(df, window_size=30, interval=60)
    anim.show()
