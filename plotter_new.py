import ast
import re
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons
from matplotlib.animation import FuncAnimation


def parse_array_safe(s):
    """
    Safely parse a stringified 'array(...)' or plain Python-list structure into Python objects.
    Strategy:
      - Replace occurrences of "array(" with "(" so that ast.literal_eval can parse inner lists.
      - Use ast.literal_eval which is safe (no code execution).
      - If parsing fails, fall back to a restricted eval that exposes only numpy.
    Returns None for NaN/empty.
    """
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return None
    s = str(s).strip()
    # Replace numpy-like "array(" with "(" so literal_eval sees parentheses with lists inside.
    s2 = re.sub(r'\barray\(', '(', s)
    try:
        return ast.literal_eval(s2)
    except Exception:
        # fallback - restricted eval with only numpy available (less ideal, but safer than full eval)
        try:
            return eval(s2, {"np": np, "__builtins__": {}})
        except Exception:
            raise ValueError(f"Could not parse state string: {s!r}")


class TrajectoryAnimator:
    """
    Handles parsing of the dataframe and animating a 3D visualization of pursuers + evader.
    Usage:
        anim = TrajectoryAnimator(df)
        anim.show()
    """

    def __init__(self, df, window_size=30, interval=5):
        """
        df: pandas DataFrame containing columns "Time" (optional) and "States" (string or already parsed).
        window_size: cubic size of view window (float or 3-element iterable)
        interval: animation update interval in ms
        """
        self.df = df.copy()
        self.interval = interval

        # window_size -> 3-vector
        if np.isscalar(window_size):
            self.window_size = np.array([window_size] * 3, dtype=float)
        else:
            self.window_size = np.array(window_size, dtype=float)

        # parse states column safely if needed
        if "States" in self.df.columns and self.df["States"].dtype == object:
            self.df["States_parsed"] = self.df["States"].apply(parse_array_safe)
        else:
            self.df["States_parsed"] = self.df["States"]

        # Extract pursuers and evader lists
        self._extract_agent_lists()

        # animation state
        self.idx = 0
        self.mode = "manual"  # or "continuous"
        self.running = False
        self.window_center = None  # will be set on first frame

        # matplotlib figure & axis
        self.fig = plt.figure(figsize=(8, 6))
        self.ax = self.fig.add_subplot(111, projection="3d")

        # create controls
        self._create_controls()

        # create animation (kept paused initially)
        self.ani = FuncAnimation(self.fig, self._update, interval=self.interval, blit=False)
        self.ani.event_source.stop()

    def _extract_agent_lists(self):
        """Populate self.evaders (list of (3,) np.arrays) and self.pursuers (list of (N,3) np.arrays)."""
        pursuers = []
        evaders = []
        for st in self.df["States_parsed"].tolist():
            if st is None:
                continue
            # Expect at least [pursuers, evader, ...]
            try:
                raw_purs = st[0]
                raw_ev = st[1]
            except Exception:
                raise ValueError("Each 'state' entry must be indexable and contain at least two elements "
                                 "(pursuers, evader). Got: %r" % (st,))

            # convert to numpy arrays; ensure pursuers is at least 2D
            purs_arr = np.array(raw_purs, dtype=float)
            purs_arr = np.atleast_2d(purs_arr)  # shape (N, 3)
            ev_arr = np.array(raw_ev, dtype=float).reshape(-1)
            if ev_arr.size != 3:
                raise ValueError("Evader position must be a 3-vector; got shape %s from %r" %
                                 (ev_arr.shape, raw_ev))
            pursuers.append(purs_arr)
            evaders.append(ev_arr)

        if len(evaders) == 0:
            raise ValueError("No valid state rows found in dataframe.")
        self.pursuers = pursuers
        self.evaders = evaders
        # time vector (optional)
        if "Time" in self.df.columns:
            self.t_vals = self.df["Time"].values[:len(evaders)]
        else:
            self.t_vals = np.arange(len(evaders))

    def _create_controls(self):
        # small control axes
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
        # if switched to continuous, start animation
        if label == "continuous" and not self.running:
            self.toggle_run()

    def _draw_frame(self, idx):
        """Draw a single frame (clears axis then draws)."""
        ax = self.ax
        ax.clear()

        e = self.evaders[idx]               # shape (3,)
        pset = self.pursuers[idx]          # shape (N,3)
        pset = np.atleast_2d(pset)

        # --- trail of evader so far ---
        trail = np.vstack(self.evaders[: idx + 1])
        if trail.shape[0] > 1:
            trail_line, = ax.plot(trail[:, 0], trail[:, 1], trail[:, 2], linewidth=1, alpha=0.6)
        else:
            trail_line = None

        # evader marker
        ev_sc = ax.scatter(e[0], e[1], e[2], s=40)
        ev_label = ax.text(e[0] + 0.15, e[1] + 0.15, e[2] + 0.15, "Evader", fontsize=9)

        # pursuers markers and small circular markers
        purs_handles = []
        for i, p in enumerate(pset):
            sc = ax.scatter(p[0], p[1], p[2], s=30)
            txt = ax.text(p[0] + 0.15, p[1] + 0.15, p[2] + 0.15, f"P{i}", fontsize=8)
            # circular ring at constant z
            theta = np.linspace(0, 2 * np.pi, 60)
            r = 0.5
            x = p[0] + r * np.cos(theta)
            y = p[1] + r * np.sin(theta)
            z = np.full_like(x, p[2])
            ring, = ax.plot(x, y, z, linestyle="-", linewidth=0.8)
            purs_handles.append((sc, txt, ring))

        # compute / update window center and limits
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

        # construct legend from chosen artists (avoid duplicate labels)
        handles = []
        labels = []
        if trail_line is not None:
            handles.append(trail_line); labels.append("Evader trail")
        handles.append(ev_sc); labels.append("Evader")
        # create a single representative pursuer marker for legend
        if purs_handles:
            handles.append(purs_handles[0][0]); labels.append("Pursuer(s)")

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
        # start / stop animation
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
        # return empty list because blit=False
        return []

    def show(self):
        # initial draw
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
