"""wallflower - ESP32 robot control, terminal-free GUI ("Robot Control" tab in wallfollower_app.py).

Run:  double-click  "Jalankan GUI.bat"  (or  py wallfollower_app.py )

Usage steps:
  1. Power on the robot. Connect to the "WallFollower" network.
  2. Click "Connect". The status turns green when the robot is reachable at 192.168.4.1:8080.
  3. Set the wall / setpoint / PID, click "Apply to robot", then "Run".
  4. "EMERGENCY STOP" (or the Esc key) stops the robot at any time.

Protocol (firmware/wall_follower_esp32_ap): text commands  SP=15 / KP=0.06 / KI= / KD= / BASE= / WALL=R / RUN=1 / GET / SAVE / STOP.
Data stream: t_ms,depan_cm,kiri_cm,kanan_cm,d_filt_cm,sp_cm,uc,uL,uR,mode
Self-test:   py gui_esp32.py --selftest
"""
import csv
import datetime
import os
import queue
import socket
import sys
import threading
import tkinter as tk
from collections import deque
from tkinter import messagebox, ttk

HOST_DEFAULT = "192.168.4.1"
PORT_DEFAULT = 8080
CSV_COLS = ["t_ms", "depan_cm", "kiri_cm", "kanan_cm", "d_filt_cm", "sp_cm", "uc", "uL", "uR", "mode"]
WINDOW_S = 30.0                                     # graph window width [s]

# folder for CSV recordings: next to the .exe (exe version) or next to this file
DATA_DIR = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------------------------- theme
BG, SURFACE, SUBTLE = "#14171B", "#1B2025", "#22282E"
INK, MUTED, LINE = "#E4E7EA", "#9AA3AD", "#2C333B"
ACCENT, ACCENT_HOVER, ACCENT_SOFT = "#57A89D", "#63B8AC", "#20302E"
OK, OK_HOVER, OK_SOFT = "#65B57F", "#72C58C", "#1E2F24"
WARN, WARN_SOFT = "#D3A45F", "#332B1D"
DANGER, DANGER_HOVER, DANGER_SOFT = "#D97A7A", "#E78C8C", "#332020"
NEUTRAL, NEUTRAL_HOVER = "#262C33", "#303740"

UI = ("Bahnschrift", 10)
UI_S = ("Bahnschrift", 9)
UIB = ("Bahnschrift SemiBold", 10)
H2 = ("Bahnschrift SemiBold", 11)
BIG = ("Bahnschrift SemiBold", 22)
HUGE = ("Bahnschrift SemiBold", 30)
MONO = ("Consolas", 9)

MODES = {0: ("Follow wall", OK, OK_SOFT), 1: ("Turn", WARN, WARN_SOFT),
         2: ("Find wall", WARN, WARN_SOFT), 3: ("Stop", MUTED, NEUTRAL)}
C_DIST, C_SP, C_U = ACCENT, INK, "#C69A6A"
BTN_INK = "#14181C"


def parse_frame(line):
    s = line.strip()
    if not s or s.startswith("#"):
        return None
    p = s.split(",")
    if len(p) != 10:
        return None
    try:
        t_ms = int(float(p[0]))
        v = [float(x) for x in p[1:9]]
        mode = int(float(p[9]))
    except ValueError:
        return None
    return dict(t_ms=t_ms, depan=v[0], kiri=v[1], kanan=v[2], dfilt=v[3],
                sp=v[4], uc=v[5], uL=v[6], uR=v[7], mode=mode)


def parse_params(line):
    """'OK SP=15.0 KP=0.0514 ... WALL=R RUN=0' (firmware GET reply) -> dict, or None."""
    s = line.strip()
    if not s.startswith("OK ") or "SP=" not in s or "KP=" not in s:
        return None
    out = {}
    for tok in s[3:].split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k.upper()] = v
    return out


class EspLink:
    def __init__(self, events):
        self.events = events
        self.sock = None
        self.alive = False
        self._lock = threading.Lock()

    def connect(self, host, port):
        s = socket.create_connection((host, port), timeout=8)
        s.settimeout(None)
        self.sock = s
        self.alive = True
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        buf = ""
        try:
            while self.alive:
                data = self.sock.recv(4096)
                if not data:
                    break
                buf += data.decode("utf-8", "ignore")
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    fr = parse_frame(line)
                    if fr:
                        self.events.put(("frame", fr))
                    elif line.strip():
                        self.events.put(("info", line.strip()))
        except Exception as e:
            if self.alive:
                self.events.put(("error", "Connection lost: %s" % e))
        finally:
            self.alive = False
            self.events.put(("closed", None))

    def send(self, line):
        if not self.alive or self.sock is None:
            raise RuntimeError("Not connected to the robot.")
        with self._lock:
            self.sock.sendall((line + "\n").encode("utf-8"))

    def close(self):
        self.alive = False
        try:
            if self.sock:
                self.sock.close()
        except OSError:
            pass


# ---------------------------------------------------------------------------------------------- base widgets
class FlatButton(tk.Button):
    """Flat button with correct hover (base color can change without being overridden by hover) and disabled state."""
    KINDS = {
        "primary": (ACCENT, BTN_INK, ACCENT_HOVER),
        "secondary": (NEUTRAL, INK, NEUTRAL_HOVER),
        "danger": (DANGER, BTN_INK, DANGER_HOVER),
        "success": (OK, BTN_INK, OK_HOVER),
        "warn": (WARN, BTN_INK, "#DFB271"),
        "selected": (ACCENT, BTN_INK, ACCENT_HOVER),
        "ghost": (SURFACE, INK, NEUTRAL),
    }

    def __init__(self, parent, text, command, kind="secondary", font=UIB, padx=14, pady=8, **kw):
        super().__init__(parent, text=text, command=command, font=font, relief="flat", bd=0,
                         padx=padx, pady=pady, cursor="hand2", highlightthickness=0, takefocus=True, **kw)
        self._enabled = True
        self._hover = False
        self.set_kind(kind)
        self.bind("<Enter>", lambda _e: self._set_hover(True))
        self.bind("<Leave>", lambda _e: self._set_hover(False))

    def set_kind(self, kind):
        self._kind = kind
        self._paint()

    def set_enabled(self, on):
        self._enabled = bool(on)
        self.configure(state="normal" if on else "disabled", cursor="hand2" if on else "arrow")
        self._paint()

    def _set_hover(self, on):
        self._hover = on
        self._paint()

    def _paint(self):
        bg, fg, hov = self.KINDS[self._kind]
        if not self._enabled:
            self.configure(bg=NEUTRAL, fg="#9AA1AC", disabledforeground="#9AA1AC", activebackground=NEUTRAL)
            return
        self.configure(bg=hov if self._hover else bg, fg=fg, activebackground=hov, activeforeground=fg)


def card(parent, title=None, pad=16):
    outer = tk.Frame(parent, bg=SURFACE, highlightthickness=1, highlightbackground=LINE)
    inner = tk.Frame(outer, bg=SURFACE)
    inner.pack(fill="both", expand=True, padx=pad, pady=(14 if title else pad, pad))
    if title:
        tk.Label(inner, text=title, font=H2, bg=SURFACE, fg=INK).pack(anchor="w", pady=(0, 10))
    body = tk.Frame(inner, bg=SURFACE)            # card body: free to use pack or grid
    body.pack(fill="both", expand=True)
    return outer, body


def entry(parent, var, width=8, font=UI):
    return tk.Entry(parent, textvariable=var, font=font, width=width, bg=SUBTLE, fg=INK, relief="flat",
                    highlightthickness=1, highlightbackground=LINE, highlightcolor=ACCENT, insertbackground=INK,
                    disabledbackground=NEUTRAL)


class Pill(tk.Frame):
    """Pill-shaped status label: colored dot + text."""

    def __init__(self, parent, bg=SURFACE):
        super().__init__(parent, bg=bg)
        self.dot = tk.Label(self, text="●", font=("Bahnschrift", 11), bg=bg)
        self.dot.pack(side="left")
        self.txt = tk.Label(self, font=UIB, bg=bg)
        self.txt.pack(side="left", padx=(4, 0))

    def set(self, text, color, soft):
        for w in (self, self.dot, self.txt):
            w.configure(bg=soft)
        self.dot.configure(fg=color)
        self.txt.configure(text=text, fg=color)
        self.configure(padx=10, pady=3)


class CadPreview:
    def __init__(self, parent, width=300, height=222):
        self.w, self.h = width, height
        self.roll_l = self.roll_r = 0.0
        self.label = tk.Label(parent, bg=SURFACE, bd=0)
        self.label.pack()
        self.info = tk.Label(parent, text="Left +0.00   Right +0.00", font=UI_S, bg=SURFACE, fg=MUTED)
        self.info.pack(anchor="w", pady=(6, 0))
        self.ready = False
        try:
            import copy
            from types import SimpleNamespace
            from PIL import Image, ImageDraw, ImageTk
            import wallfollower_sim_rev12 as sim
            self.copy, self.Image, self.ImageDraw, self.ImageTk = copy, Image, ImageDraw, ImageTk
            self.mesh = sim.RobotMesh(open(os.path.join(DATA_DIR, "robot_mesh.npz"), "rb").read())
            self.psi = sim.CAM["psi"]
            self.pose = SimpleNamespace(th=0.0, x=0.0, y=0.0, roll_l=0.0, roll_r=0.0,
                                        caster_phi=0.0, roll_c=0.0)
            P, _ = self.mesh.frame(self.pose, self.psi)
            x0, y0 = P[..., 0].min(), P[..., 1].min()
            x1, y1 = P[..., 0].max(), P[..., 1].max()
            m = 12
            self._s = min((width - 2 * m) / (x1 - x0), (height - 2 * m) / (y1 - y0))
            self._ox = width / 2 - (x0 + x1) / 2 * self._s
            self._oy = height / 2 + (y0 + y1) / 2 * self._s
            self._base = Image.new("RGBA", (width, height), SURFACE)
            self._body = self._layer(("body", "cs", "cw"))
            self._photo = None
            self.ready = True
            self._paint()
        except Exception:
            self.info.configure(text="CAD preview unavailable")

    def _layer(self, names):
        sub = self.copy.copy(self.mesh)
        sub.g = {k: self.mesh.g[k] for k in names}
        P, C = sub.frame(self.pose, self.psi)
        img = self.Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        d = self.ImageDraw.Draw(img)
        s, ox, oy = self._s, self._ox, self._oy
        for tri, col in zip(P, C):
            pts = [(ox + a * s, oy - b * s) for a, b in tri]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            if (max(xs) - min(xs)) * (max(ys) - min(ys)) < 0.8:
                continue
            d.polygon(pts, fill=tuple(int(v * 255) for v in col))
        return img

    def _paint(self):
        img = self._base.copy()
        img.alpha_composite(self._layer(("wl", "wr")))
        img.alpha_composite(self._body)
        self._photo = self.ImageTk.PhotoImage(img)
        self.label.configure(image=self._photo)

    def update(self, uL, uR, dt):
        if not self.ready:
            return
        self.roll_l += uL * 14.0 * dt
        self.roll_r += uR * 14.0 * dt
        self.pose.roll_l, self.pose.roll_r = self.roll_l, self.roll_r
        self._paint()
        self.info.configure(text="Left %+.2f   Right %+.2f" % (uL, uR))


# ---------------------------------------------------------------------------------------------- application
class App:
    def __init__(self, container, window=None):
        self.root = container
        self.window = window or container
        self.events = queue.Queue()
        self.link = EspLink(self.events)
        self.connected = False
        self.connecting = False
        self.recording = False
        self.csv_file = None
        self.csv_writer = None
        self.csv_rows = 0
        self.t0 = None
        self.last_t_ms = None
        self.series = {k: deque(maxlen=2000) for k in ("t", "dist", "sp", "u")}
        self.running = False
        self._dirty = False
        self._needs_controls = []

        container.configure(bg=BG)
        if isinstance(self.window, tk.Tk) and self.window is container:
            self.window.title("wallflower - Robot Control")
            self.window.geometry("1280x800")
            self.window.minsize(1100, 680)

        wrap = tk.Frame(container, bg=BG)
        wrap.pack(fill="both", expand=True, padx=16, pady=(12, 12))
        wrap.columnconfigure(1, weight=1)
        wrap.rowconfigure(1, weight=1)

        self._build_connection(wrap)
        self._build_left(wrap)
        self._build_right(wrap)
        self._build_statusbar(wrap)
        self._update_enabled()

        self.window.bind("<Escape>", lambda _e: self.emergency_stop(), add="+")
        if self.window is container:
            self.window.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(100, self._tick)

    # ------------------------------------------------------------------ layout
    def _build_connection(self, parent):
        outer, f = card(parent, pad=12)
        outer.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 12))
        f.columnconfigure(2, weight=1)

        self.pill = Pill(f)
        self.pill.grid(row=0, column=0, sticky="w")
        self.conn_hint = tk.Label(f, font=UI, bg=SURFACE, fg=MUTED)
        self.conn_hint.grid(row=0, column=1, sticky="w", padx=(14, 0))

        right = tk.Frame(f, bg=SURFACE)
        right.grid(row=0, column=3, sticky="e")
        tk.Label(right, text="Robot IP", font=UI, bg=SURFACE, fg=MUTED).pack(side="left")
        self.ip_var = tk.StringVar(value=HOST_DEFAULT)
        self.ip_entry = entry(right, self.ip_var, width=13)
        self.ip_entry.pack(side="left", padx=(8, 14), ipady=5)
        tk.Label(right, text="Port", font=UI, bg=SURFACE, fg=MUTED).pack(side="left")
        self.port_var = tk.StringVar(value=str(PORT_DEFAULT))
        self.port_entry = entry(right, self.port_var, width=6)
        self.port_entry.pack(side="left", padx=(8, 14), ipady=5)
        self.connect_btn = FlatButton(right, "Connect", self.toggle_connect, "primary", padx=18)
        self.connect_btn.pack(side="left")
        self.set_state("off")

    def _build_left(self, parent):
        left = tk.Frame(parent, bg=BG, width=340)
        left.grid(row=1, column=0, sticky="nsw", padx=(0, 12))
        left.grid_propagate(False)
        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)

        # ---- run / stop
        outer, f = card(left, "Robot")
        outer.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        f.columnconfigure(0, weight=1)
        self.run_btn = FlatButton(f, "▶  Run", self.toggle_run, "success", font=H2, pady=12)
        self.run_btn.grid(row=0, column=0, sticky="ew")
        self._needs_controls.append(self.run_btn)
        self.stop_btn = FlatButton(f, "EMERGENCY STOP", self.emergency_stop, "danger", font=H2, pady=12)
        self.stop_btn.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        tk.Label(f, text="The Esc key also stops the robot.", font=UI_S, bg=SURFACE, fg=MUTED).grid(
            row=2, column=0, sticky="w", pady=(6, 0))

        # ---- settings
        outer, f = card(left, "Settings")
        outer.grid(row=1, column=0, sticky="nsew")
        f.columnconfigure(0, weight=1)

        tk.Label(f, text="Wall to follow", font=UI, bg=SURFACE, fg=MUTED).grid(row=0, column=0, sticky="w")
        seg = tk.Frame(f, bg=LINE, padx=1, pady=1)
        seg.grid(row=1, column=0, sticky="ew", pady=(4, 14))
        seg.columnconfigure(0, weight=1, uniform="w")
        seg.columnconfigure(1, weight=1, uniform="w")
        self.wall_var = tk.StringVar(value="R")
        self.wall_btns = {}
        for i, (val, txt) in enumerate((("L", "Left"), ("R", "Right"))):
            b = FlatButton(seg, txt, lambda v=val: self.set_wall(v), "ghost", pady=7)
            b.grid(row=0, column=i, sticky="ew", padx=(0, 1) if i == 0 else 0)
            self.wall_btns[val] = b
        self._paint_wall()

        tk.Label(f, text="Distance to wall (setpoint)", font=UI, bg=SURFACE, fg=MUTED).grid(row=2, column=0, sticky="w")
        sp_row = tk.Frame(f, bg=SURFACE)
        sp_row.grid(row=3, column=0, sticky="ew", pady=(2, 0))
        sp_row.columnconfigure(1, weight=1)
        self.sp_var = tk.DoubleVar(value=15.0)
        FlatButton(sp_row, "−", lambda: self._nudge_sp(-0.5), "secondary", font=H2, padx=12, pady=2).grid(row=0, column=0)
        self.sp_lbl = tk.Label(sp_row, font=BIG, bg=SURFACE, fg=INK)
        self.sp_lbl.grid(row=0, column=1)
        FlatButton(sp_row, "+", lambda: self._nudge_sp(0.5), "secondary", font=H2, padx=12, pady=2).grid(row=0, column=2)
        self.sp_scale = tk.Scale(f, from_=6, to=38, resolution=0.5, orient="horizontal", variable=self.sp_var,
                                 showvalue=False, bg=ACCENT, activebackground=ACCENT_HOVER, troughcolor=LINE,
                                 sliderrelief="flat", sliderlength=22, width=10, bd=0, highlightthickness=0,
                                 relief="flat", cursor="hand2", command=lambda _v: self._snap_sp())
        self.sp_scale.grid(row=4, column=0, sticky="ew", pady=(6, 14))
        self._snap_sp()

        tk.Label(f, text="PID gains and speed", font=UI, bg=SURFACE, fg=MUTED).grid(row=5, column=0, sticky="w")
        grid = tk.Frame(f, bg=SURFACE)
        grid.grid(row=6, column=0, sticky="ew", pady=(4, 14))
        self.num_vars = {}
        for i, (key, label, default) in enumerate((("KP", "Kp", "0.0514"), ("KI", "Ki", "0.0083"),
                                                   ("KD", "Kd", "0.005"), ("BASE", "Speed", "0.12"))):
            grid.columnconfigure(i, weight=1, uniform="g")
            tk.Label(grid, text=label, font=UI_S, bg=SURFACE, fg=MUTED).grid(row=0, column=i, sticky="w",
                                                                           padx=(0 if i == 0 else 6, 0))
            v = tk.StringVar(value=default)
            entry(grid, v, width=7).grid(row=1, column=i, sticky="ew", padx=(0 if i == 0 else 6, 0), ipady=5)
            self.num_vars[key] = v

        self.apply_btn = FlatButton(f, "Apply to robot", self.apply_settings, "primary")
        self.apply_btn.grid(row=7, column=0, sticky="ew")
        row2 = tk.Frame(f, bg=SURFACE)
        row2.grid(row=8, column=0, sticky="ew", pady=(8, 0))
        row2.columnconfigure(0, weight=1, uniform="r")
        row2.columnconfigure(1, weight=1, uniform="r")
        self.get_btn = FlatButton(row2, "Read from robot", self.send_get, "secondary", font=UI)
        self.get_btn.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.save_btn = FlatButton(row2, "Save permanently", self.send_save, "secondary", font=UI)
        self.save_btn.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        self._needs_controls += [self.apply_btn, self.get_btn, self.save_btn]
        tk.Label(f, text="Save permanently = kept by the robot after power-off.", font=UI_S, bg=SURFACE,
                 fg=MUTED, wraplength=300, justify="left").grid(row=9, column=0, sticky="w", pady=(6, 0))

    def _build_right(self, parent):
        right = tk.Frame(parent, bg=BG)
        right.grid(row=1, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)

        # ---- number cards
        tiles = tk.Frame(right, bg=BG)
        tiles.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        for i in range(5):                            # one uniform group: fixed width, distance card 1.6x wider
            tiles.columnconfigure(i, weight=16 if i == 0 else 10, uniform="t")

        outer, f = card(tiles, pad=14)
        outer.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        tk.Label(f, text="Distance to wall", font=UI, bg=SURFACE, fg=MUTED).pack(anchor="w")
        r = tk.Frame(f, bg=SURFACE)
        r.pack(anchor="w")
        self.dist_lbl = tk.Label(r, text="–", font=HUGE, bg=SURFACE, fg=INK)
        self.dist_lbl.pack(side="left")
        tk.Label(r, text="cm", font=UI, bg=SURFACE, fg=MUTED).pack(side="left", anchor="s", pady=(0, 9), padx=(4, 0))
        self.err_lbl = tk.Label(f, text="setpoint –", font=UI, bg=SURFACE, fg=MUTED)
        self.err_lbl.pack(anchor="w")

        self.tile_vals = {}
        for i, (key, label, unit) in enumerate((("depan", "Front sensor", "cm"), ("kiri", "Left sensor", "cm"),
                                                ("kanan", "Right sensor", "cm"), ("uc", "Control u", ""))):
            outer, f = card(tiles, pad=14)
            outer.grid(row=0, column=i + 1, sticky="nsew", padx=(0, 8 if i < 3 else 0))
            tk.Label(f, text=label, font=UI, bg=SURFACE, fg=MUTED).pack(anchor="w")
            rr = tk.Frame(f, bg=SURFACE)
            rr.pack(anchor="w")
            lbl = tk.Label(rr, text="–", font=BIG, bg=SURFACE, fg=INK)
            lbl.pack(side="left")
            if unit:
                tk.Label(rr, text=unit, font=UI_S, bg=SURFACE, fg=MUTED).pack(side="left", anchor="s", pady=(0, 6),
                                                                          padx=(3, 0))
            self.tile_vals[key] = lbl
            if key == "uc":
                self.mode_pill = Pill(f)
                self.mode_pill.pack(anchor="w", pady=(4, 0))
                self.mode_pill.set("No data yet", MUTED, NEUTRAL)

        # ---- chart + live CAD preview
        mid = tk.Frame(right, bg=BG)
        mid.grid(row=1, column=0, sticky="nsew", pady=(0, 12))
        mid.columnconfigure(1, weight=1)
        mid.rowconfigure(0, weight=1)

        outer, f = card(mid, pad=10)
        outer.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        self.cad = CadPreview(f)

        outer, f = card(mid, pad=10)
        outer.grid(row=0, column=1, sticky="nsew")
        self._build_chart(f)

        # ---- record + log
        bottom = tk.Frame(right, bg=BG)
        bottom.grid(row=2, column=0, sticky="ew")
        bottom.columnconfigure(1, weight=1)
        outer, f = card(bottom, pad=12)
        outer.grid(row=0, column=0, sticky="nsw", padx=(0, 12))
        self.rec_btn = FlatButton(f, "●  Record data", self.toggle_record, "secondary")
        self.rec_btn.grid(row=0, column=0, sticky="w")
        FlatButton(f, "Open folder", self.open_folder, "ghost", font=UI).grid(row=0, column=1, sticky="w", padx=(6, 0))
        self.rec_lbl = tk.Label(f, text="Data is saved as CSV.", font=UI_S, bg=SURFACE, fg=MUTED)
        self.rec_lbl.grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))

        outer, f = card(bottom, pad=10)
        outer.grid(row=0, column=1, sticky="nsew")
        f.columnconfigure(0, weight=1)
        top = tk.Frame(f, bg=SURFACE)
        top.grid(row=0, column=0, sticky="ew")
        tk.Label(top, text="Robot messages", font=UIB, bg=SURFACE, fg=INK).pack(side="left")
        FlatButton(top, "Guide", self.show_help, "ghost", font=UI_S, padx=8, pady=2).pack(side="right")
        self.log = tk.Text(f, height=3, font=MONO, bg=SUBTLE, fg=MUTED, relief="flat", bd=0, padx=8, pady=6,
                           highlightthickness=0, state="disabled", wrap="none")
        self.log.grid(row=1, column=0, sticky="ew", pady=(6, 0))

    def _build_chart(self, parent):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        self.fig = Figure(figsize=(6, 4), dpi=100, facecolor=SURFACE)
        gs = self.fig.add_gridspec(2, 1, height_ratios=(2.2, 1), hspace=0.12, left=0.07, right=0.985, top=0.9, bottom=0.1)
        self.ax = self.fig.add_subplot(gs[0])
        self.ax_u = self.fig.add_subplot(gs[1], sharex=self.ax)
        for a in (self.ax, self.ax_u):
            a.set_facecolor(SURFACE)
            for s in ("top", "right"):
                a.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                a.spines[s].set_color(LINE)
            a.tick_params(colors=MUTED, labelsize=8, length=0)
            a.grid(True, color=LINE, linewidth=0.7)
        self.ax.tick_params(labelbottom=False)
        self.ax.set_ylim(0, 42)
        self.ax_u.set_ylim(-0.65, 0.65)
        self.ax.set_xlim(-WINDOW_S, 0)
        self.ax.set_title("Distance to wall (cm)", loc="left", fontsize=9.5, color=INK, fontfamily="Bahnschrift")
        self.ax_u.set_title("Control output u", loc="left", fontsize=9.5, color=INK, fontfamily="Bahnschrift")
        self.ax_u.set_xlabel("time (s)", color=MUTED, fontsize=8)
        # data lines drawn with blit (animated=True): axis background drawn once, only lines updated
        (self.ln_dist,) = self.ax.plot([], [], color=C_DIST, lw=2.0, label="measured", animated=True)
        (self.ln_sp,) = self.ax.plot([], [], color=C_SP, lw=1.2, ls=(0, (5, 3)), alpha=0.7, label="setpoint",
                                     animated=True)
        (self.ln_u,) = self.ax_u.plot([], [], color=C_U, lw=1.5, animated=True)
        self.ax_u.axhline(0, color=LINE, lw=1)
        leg = self.ax.legend(loc="upper right", fontsize=8, frameon=False, ncol=2,
                             bbox_to_anchor=(1.0, 1.16))
        for t in leg.get_texts():
            t.set_color(MUTED)
        self.empty_txt = self.ax.text(0.5, 0.5, "No data yet.\nConnect to the robot to see the chart.",
                                      transform=self.ax.transAxes, ha="center", va="center", fontsize=10,
                                      color=MUTED, linespacing=1.6)
        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self._bg = None
        self.canvas.mpl_connect("draw_event", self._on_canvas_draw)
        self.canvas.get_tk_widget().configure(bg=SURFACE, highlightthickness=0)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def _build_statusbar(self, parent):
        self.status = tk.Label(parent, text="", font=UI, bg=BG, fg=MUTED, anchor="w")
        self.status.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        self.say("Ready. Connect to \"WallFollower\", then click Connect.")

    # ------------------------------------------------------------------ display status
    def say(self, text, color=MUTED):
        self.status.configure(text=text, fg=color)

    def logline(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        if int(self.log.index("end-1c").split(".")[0]) > 300:
            self.log.delete("1.0", "50.0")
        self.log.see("end")
        self.log.configure(state="disabled")

    def set_state(self, kind, detail=""):
        text, color, soft = {
            "off": ("Not connected", MUTED, NEUTRAL),
            "connecting": ("Connecting…", WARN, WARN_SOFT),
            "on": ("Connected", OK, OK_SOFT),
            "error": ("Connection failed", DANGER, DANGER_SOFT),
        }[kind]
        self.pill.set(text, color, soft)
        hint = {"off": "",
                "connecting": "Contacting robot at %s" % detail,
                "on": "Robot %s" % detail,
                "error": "Check WiFi \"WallFollower\" and that the robot is on"}[kind]
        self.conn_hint.configure(text=hint)

    def _update_enabled(self):
        for b in self._needs_controls:
            b.set_enabled(self.connected)
        for e in (self.ip_entry, self.port_entry):
            e.configure(state="disabled" if (self.connected or self.connecting) else "normal")

    def _paint_wall(self):
        for val, b in self.wall_btns.items():
            b.set_kind("selected" if val == self.wall_var.get() else "ghost")

    def _snap_sp(self):
        v = round(self.sp_var.get() * 2) / 2
        if abs(v - self.sp_var.get()) > 1e-9:
            self.sp_var.set(v)
        self.sp_lbl.configure(text="%.1f cm" % v)

    def _nudge_sp(self, d):
        self.sp_var.set(min(38.0, max(6.0, self.sp_var.get() + d)))
        self._snap_sp()

    def _reset_run(self):
        self.running = False
        self.run_btn.configure(text="▶  Run")
        self.run_btn.set_kind("success")

    # ------------------------------------------------------------------ connection
    def toggle_connect(self):
        if self.connected or self.connecting:
            self.disconnect()
            return
        host = self.ip_var.get().strip()
        try:
            port = int(self.port_var.get().strip())
        except ValueError:
            messagebox.showerror("Invalid port", "Port must be a number, for example 8080.")
            return
        self.connecting = True
        self.connect_btn.configure(text="Cancel")
        self.connect_btn.set_kind("secondary")
        self.set_state("connecting", "%s:%d" % (host, port))
        self.say("Connecting to %s:%d …" % (host, port))
        self._update_enabled()
        threading.Thread(target=self._connect_worker, args=(host, port), daemon=True).start()

    def _connect_worker(self, host, port):
        try:
            self.link.connect(host, port)
            self.events.put(("open", "%s:%d" % (host, port)))
        except Exception as e:
            self.events.put(("connect_error", str(e)))

    def disconnect(self):
        if self.link.alive:
            try:
                self.link.send("RUN=0")              # robot stops before disconnecting
            except Exception:
                pass
        self.link.close()
        self._reset_run()
        self.connected = False
        self.connecting = False
        self.connect_btn.configure(text="Connect")
        self.connect_btn.set_kind("primary")
        self.set_state("off")
        self._update_enabled()
        self.say("Disconnected.")

    def send_raw(self, line):
        try:
            self.link.send(line)
            self.logline("→ " + line)
            return True
        except Exception as e:
            self.say("Failed to send: %s" % e, DANGER)
            return False

    # ------------------------------------------------------------------ commands
    def _read_numbers(self):
        out = {}
        for key, v in self.num_vars.items():
            try:
                out[key] = float(v.get().replace(",", "."))
            except ValueError:
                label = {"KP": "Kp", "KI": "Ki", "KD": "Kd", "BASE": "Speed"}[key]
                messagebox.showerror("Invalid value", "%s must be a number (example 0.05)." % label)
                return None
        if not 0.0 <= out["BASE"] <= 1.0:
            messagebox.showerror("Invalid value", "Speed must be between 0 and 1.")
            return None
        return out

    def apply_settings(self):
        nums = self._read_numbers()
        if nums is None:
            return
        lines = ["WALL=%s" % self.wall_var.get(), "SP=%.1f" % self.sp_var.get()]
        lines += ["%s=%g" % (k, nums[k]) for k in ("KP", "KI", "KD", "BASE")]
        if all(self.send_raw(x) for x in lines):
            self.say("Applied: wall %s, setpoint %.1f cm, Kp=%g Ki=%g Kd=%g, speed %g" % (
                "left" if self.wall_var.get() == "L" else "right", self.sp_var.get(),
                nums["KP"], nums["KI"], nums["KD"], nums["BASE"]), OK)

    def send_get(self):
        if self.send_raw("GET"):
            self.say("Reading settings from the robot…")

    def send_save(self):
        if self.send_raw("SAVE"):
            self.say("Settings saved to the robot memory.", OK)

    def set_wall(self, val):
        self.wall_var.set(val)
        self._paint_wall()
        if self.connected and self.send_raw("WALL=%s" % val):
            self.say("Wall: %s" % ("left" if val == "L" else "right"))

    def toggle_run(self):
        target = not self.running
        if self.send_raw("RUN=%d" % (1 if target else 0)):
            self.running = target
            if target:
                self.run_btn.configure(text="■  Stop")
                self.run_btn.set_kind("warn")
                self.say("Robot running. Press Esc for emergency stop.", OK)
            else:
                self._reset_run()
                self.say("Robot stopped.")

    def emergency_stop(self):
        self._reset_run()
        if not self.link.alive:
            self.say("Not connected: STOP not sent. Turn off the robot manually if needed.", DANGER)
            return
        try:
            self.link.send("STOP")
            self.link.send("RUN=0")
            self.logline("→ STOP")
            self.say("STOP sent. Robot stopped.", DANGER)
        except Exception as e:
            self.say("STOP failed to send (%s). Turn off the robot manually!" % e, DANGER)

    def _apply_params(self, p):
        """fill the fields with the values currently used by the robot (GET reply / on connect)."""
        try:
            if "SP" in p:
                self.sp_var.set(float(p["SP"]))
                self._snap_sp()
            for k in ("KP", "KI", "KD", "BASE"):
                if k in p:
                    self.num_vars[k].set("%g" % float(p[k]))
        except ValueError:
            return
        if p.get("WALL") in ("L", "R"):
            self.wall_var.set(p["WALL"])
            self._paint_wall()
        if p.get("RUN") == "1" and not self.running:
            self.running = True
            self.run_btn.configure(text="■  Stop")
            self.run_btn.set_kind("warn")
        elif p.get("RUN") == "0" and self.running:
            self._reset_run()

    # ------------------------------------------------------------------ record
    def toggle_record(self):
        if self.recording:
            self.recording = False
            if self.csv_file:
                self.csv_file.close()
            self.csv_file = None
            self.csv_writer = None
            self.rec_btn.configure(text="●  Record data")
            self.rec_btn.set_kind("secondary")
            self.rec_lbl.configure(text="Saved: %s (%d rows)" % (self._rec_name, self.csv_rows), fg=OK)
            return
        name = "data_robot_%s.csv" % datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(DATA_DIR, name)
        try:
            self.csv_file = open(path, "w", newline="")
        except OSError as e:
            messagebox.showerror("Recording failed", "Could not create file:\n%s\n\n%s" % (path, e))
            return
        self._rec_name = name
        self.csv_rows = 0
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow(CSV_COLS)
        self.recording = True
        self.rec_btn.configure(text="■  Stop recording")
        self.rec_btn.set_kind("danger")
        self.rec_lbl.configure(text="Recording to %s" % name, fg=INK)

    def open_folder(self):
        try:
            os.startfile(DATA_DIR)                   # Windows
        except AttributeError:
            import subprocess
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", DATA_DIR])
        except OSError as e:
            self.say("Could not open folder: %s" % e, DANGER)

    # ------------------------------------------------------------------ incoming data
    def _tick(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "open":
                    if not self.connecting:          # user already pressed Cancel
                        self.link.close()
                        continue
                    self.connected = True
                    self.connecting = False
                    self.connect_btn.configure(text="Disconnect")
                    self.connect_btn.set_kind("secondary")
                    self.set_state("on", payload)
                    self._update_enabled()
                    self.say("Connected to %s. Robot ready." % payload, OK)
                elif kind == "connect_error":
                    if not self.connecting:          # cancelled by user -> no error message needed
                        continue
                    self.connecting = False
                    self.connect_btn.configure(text="Connect")
                    self.connect_btn.set_kind("primary")
                    self.set_state("error")
                    self._update_enabled()
                    self.say("Connection failed: %s" % payload, DANGER)
                    messagebox.showerror("Connection failed",
                                         "Could not connect to the robot.\n\n"
                                         "1. Connect to the WiFi network \"WallFollower\".\n"
                                         "2. The robot is powered on.\n3. IP and port are correct (192.168.4.1 : 8080).\n\n"
                                         "Detail: %s" % payload)
                elif kind == "frame":
                    self._on_frame(payload)
                elif kind == "info":
                    self.logline("← " + payload)
                    p = parse_params(payload)
                    if p:
                        self._apply_params(p)
                elif kind in ("error", "closed"):
                    if self.connected:
                        self.connected = False
                        self._reset_run()
                        self.connect_btn.configure(text="Connect")
                        self.connect_btn.set_kind("primary")
                        self.set_state("error" if kind == "error" else "off")
                        self._update_enabled()
                        self.say(payload if kind == "error" else "Connection closed by the robot.", DANGER)
        except queue.Empty:
            pass
        if self._dirty:
            self._dirty = False
            self._draw()
        self.root.after(100, self._tick)

    def _on_frame(self, fr):
        if self.t0 is None or (self.last_t_ms is not None and fr["t_ms"] < self.last_t_ms):
            self.t0 = fr["t_ms"]                      # start of data / robot restart
            for d in self.series.values():
                d.clear()
        self.last_t_ms = fr["t_ms"]
        t = (fr["t_ms"] - self.t0) / 1000.0
        s = self.series
        s["t"].append(t); s["dist"].append(fr["dfilt"]); s["sp"].append(fr["sp"]); s["u"].append(fr["uc"])

        def cm(v):
            return "200+" if v >= 199.5 else "%.1f" % v
        self.dist_lbl.configure(text="%.1f" % fr["dfilt"])
        err = fr["dfilt"] - fr["sp"]
        col = OK if abs(err) <= 1.5 else (WARN if abs(err) <= 4 else DANGER)
        if fr["mode"] == 3:
            col = MUTED
        self.err_lbl.configure(text="setpoint %.1f cm  ·  difference %+.1f cm" % (fr["sp"], err), fg=col)
        self.tile_vals["depan"].configure(text=cm(fr["depan"]))
        self.tile_vals["kiri"].configure(text=cm(fr["kiri"]))
        self.tile_vals["kanan"].configure(text=cm(fr["kanan"]))
        self.tile_vals["uc"].configure(text="%+.3f" % fr["uc"])
        name, c, soft = MODES.get(fr["mode"], ("Mode %d" % fr["mode"], MUTED, NEUTRAL))
        self.mode_pill.set(name, c, soft)
        self.cad.update(fr["uL"], fr["uR"], 0.1)
        if self.recording and self.csv_writer:
            self.csv_writer.writerow([fr["t_ms"], fr["depan"], fr["kiri"], fr["kanan"],
                                      fr["dfilt"], fr["sp"], fr["uc"], fr["uL"], fr["uR"], fr["mode"]])
            self.csv_rows += 1
            if self.csv_rows % 50 == 0:
                self.rec_lbl.configure(text="Recording to %s  ·  %d rows" % (self._rec_name, self.csv_rows))
        self._dirty = True

    def _on_canvas_draw(self, _e):
        """after a full draw (initial / window resize): save the background, then draw lines on top."""
        self._bg = self.canvas.copy_from_bbox(self.fig.bbox)
        self._blit_lines()

    def _blit_lines(self):
        for a, lines in ((self.ax, (self.ln_dist, self.ln_sp)), (self.ax_u, (self.ln_u,))):
            for ln in lines:
                a.draw_artist(ln)

    def _draw(self):
        s = self.series
        if not s["t"]:
            return
        t_now = s["t"][-1]
        t = [x - t_now for x in s["t"]]
        self.ln_dist.set_data(t, list(s["dist"]))
        self.ln_sp.set_data(t, list(s["sp"]))
        self.ln_u.set_data(t, list(s["u"]))
        if self.empty_txt.get_visible() or self._bg is None:
            self.empty_txt.set_visible(False)
            self.canvas.draw_idle()                  # new background (without empty message); lines follow via draw_event
            return
        self.canvas.restore_region(self._bg)
        self._blit_lines()
        self.canvas.blit(self.fig.bbox)

    # ------------------------------------------------------------------ misc
    def show_help(self):
        win = tk.Toplevel(self.root)
        win.title("Guide")
        win.configure(bg=SURFACE)
        win.resizable(False, False)
        win.transient(self.window)
        tk.Label(win, text="How to use", font=("Bahnschrift SemiBold", 14), bg=SURFACE, fg=INK).pack(
            anchor="w", padx=24, pady=(20, 12))
        steps = (
            ("Power on the robot", "Wait a few seconds for the robot WiFi to become active."),
            ("Connect the WiFi", "Select the \"WallFollower\" network."),
            ("Click Connect", "The status turns green \"Connected\". Robot settings are read automatically."),
            ("Set and apply", "Choose the wall, setpoint, PID gains, then click \"Apply to robot\"."),
            ("Run", "Click \"Run\". \"EMERGENCY STOP\" or the Esc key stops it instantly."),
            ("Record (optional)", "\"Record data\" saves a CSV for identification in the Simulation / MATLAB tab."),
        )
        for i, (head, body) in enumerate(steps, 1):
            row = tk.Frame(win, bg=SURFACE)
            row.pack(fill="x", padx=24, pady=4)
            tk.Label(row, text=str(i), font=UIB, bg=ACCENT_SOFT, fg=ACCENT, width=2).pack(side="left", anchor="n")
            col = tk.Frame(row, bg=SURFACE)
            col.pack(side="left", padx=(10, 0))
            tk.Label(col, text=head, font=UIB, bg=SURFACE, fg=INK).pack(anchor="w")
            tk.Label(col, text=body, font=UI, bg=SURFACE, fg=MUTED, wraplength=380, justify="left").pack(anchor="w")
        tk.Label(win, text="Failed to connect? Make sure you are still on \"WallFollower\" (Windows sometimes "
                           "switches automatically to another WiFi because the robot network has no internet).",
                 font=UI_S, bg=SURFACE, fg=MUTED, wraplength=430, justify="left").pack(anchor="w", padx=24, pady=(12, 0))
        FlatButton(win, "Got it", win.destroy, "primary").pack(anchor="e", padx=24, pady=(14, 20))

    def shutdown(self):
        try:
            if self.link.alive:
                self.link.send("STOP")
                self.link.send("RUN=0")
        except Exception:
            pass
        self.link.close()
        if self.csv_file:
            self.csv_file.close()
            self.csv_file = None

    def on_close(self):
        self.shutdown()
        self.window.destroy()


def setup_styles(root):
    """shared ttk styles (slider)."""
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass
    style.configure("WF.Horizontal.TScale", background=ACCENT, troughcolor=LINE, bordercolor=SURFACE,
                    lightcolor=ACCENT, darkcolor=ACCENT, sliderthickness=16, gripcount=0)
    style.map("WF.Horizontal.TScale", background=[("active", ACCENT_HOVER)])
    return style


def run_gui():
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "matplotlib"])
    import wallfollower_app
    wallfollower_app.main()


def _selftest():
    line = "541654,107.0,122.9,200.0,40.00,15.0,0.0000,0.000,0.000,3"
    fr = parse_frame(line)
    assert fr and fr["depan"] == 107.0 and fr["mode"] == 3 and fr["sp"] == 15.0, fr
    assert parse_frame("OK SP=15") is None
    assert parse_frame("# comment") is None
    assert parse_frame("") is None
    p = parse_params("OK SP=18.0 KP=0.0600 KI=0.0100 KD=0.0050 BASE=0.150 WALL=L RUN=0")
    assert p and p["SP"] == "18.0" and p["WALL"] == "L" and p["BASE"] == "0.150", p
    assert parse_params("OK SP=15.0") is None

    import socket as _s
    srv = _s.socket(_s.AF_INET, _s.SOCK_STREAM)
    srv.setsockopt(_s.SOL_SOCKET, _s.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    got = {}

    def server():
        conn, _ = srv.accept()
        conn.sendall((line + "\nOK\n").encode())
        got["cmd"] = conn.recv(64).decode().strip()
        conn.close()

    threading.Thread(target=server, daemon=True).start()
    q = queue.Queue()
    link = EspLink(q)
    link.connect("127.0.0.1", port)
    link.send("SP=15.0")
    frames, infos = [], []
    import time
    deadline = time.time() + 3
    while time.time() < deadline and (not frames or not infos):
        try:
            kind, payload = q.get(timeout=0.5)
        except queue.Empty:
            continue
        if kind == "frame":
            frames.append(payload)
        elif kind == "info":
            infos.append(payload)
    link.close()
    srv.close()
    assert frames and frames[0]["kiri"] == 122.9, frames
    assert infos == ["OK"], infos
    assert got.get("cmd") == "SP=15.0", got
    print("SELFTEST OK: parser + socket send/receive")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        run_gui()
