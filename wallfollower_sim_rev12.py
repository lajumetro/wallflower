"""wallflower - SIMULASI 3D  rev12  -  PID, Ziegler-Nichols, setpoint dinamis, identifikasi sistem, MATLAB

Jalankan :  python wallfollower_sim_rev12.py        (Windows: py wallfollower_sim_rev12.py)
Berkas   :  wf_core.py (inti simulasi, WAJIB satu folder)   robot_mesh.npz (opsional; sudah disertakan)
Library  :  numpy, matplotlib  (dipasang otomatis bila belum ada);  scipy & matlabengine opsional

Yang baru di rev12
  * Robot 3D diganti dengan model CAD WallFollower_Assembly_rev13.step (bodi, PCB, baterai 3S, motor TT, roda 5-spoke,
    caster).  Revisi CAD berikutnya: buat ulang robot_mesh.npz dengan skrip step_to_mesh.py (tidak disertakan di folder ini).
  * Setpoint tidak harus garis lurus: Konstan, Step, Kotak, Tangga, Segitiga, Sinus, Chirp, PRBS, atau CSV sendiri
    (tombol 'Panel Setpoint / ID / MATLAB' di panel Kontrol).
  * Identifikasi sistem: motor (kecepatan sudut roda vs perintah) dan dinamika lateral (PID -> jarak dinding, loop tertutup),
    lalu tuning PID dari model hasil identifikasi dan uji step pada simulator.
  * Integrasi MATLAB: ekspor data, MATLAB Engine (Python -> MATLAB), dan folder matlab/ (MATLAB -> Python lewat py.wf_core).
  * Default mengikuti laporan: dinding KANAN, jarak 15 cm, kecepatan jelajah 0,20 m/s, daya profil A; ada profil daya C (3S).
"""
import os
import subprocess
import sys


def _ensure(pkg, imp=None):
    try:
        __import__(imp or pkg)
    except ImportError:
        print(f"Memasang {pkg} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])
        import importlib
        import site
        us = site.getusersitepackages()
        if us not in sys.path:
            sys.path.append(us)
        importlib.invalidate_caches()


_ensure("numpy")
_ensure("matplotlib")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import math
from collections import deque

import numpy as np

from wf_core import *                                      # noqa: F401,F403  (inti simulasi)
from wf_core import (DEFAULT_PROF, FOOT, FP, K6, POWER, PROFILE_HELP, PROFILE_KINDS, R_CASTER, R_WHEEL, SENS_POS,  # noqa
                     SENS_Z, STARTS_LABIRIN, T_WALL, H_WALL, TRACK, WHEEL_Y, World, Sim, DT, ANG_SIDE_CAD, CASTER_X,
                     MatlabLink, base_for_v0, default_params, export_exchange, identify_lateral, identify_motor,
                     labirin_start, load_profile_csv, matlab_engine_available, read_matlab_result, report_model,
                     setpoint_at, setpoint_series, start_pose, step_test, straight_x0, tune_from_model, v0_of_base,
                     zn_gains, zn_search, ZN_RULES)

# ---------------------------------------------------------------------------
# PROYEKSI 3D (isometrik, kamera dapat diputar) + MESH ROBOT DARI MODEL CAD
# ---------------------------------------------------------------------------

def _mesh_bytes():
    """robot_mesh.npz di sebelah berkas ini (dari skrip step_to_mesh.py, terpisah) diutamakan; bila tidak ada pakai mesh tertanam."""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "robot_mesh.npz")
    if os.path.exists(p):
        return open(p, "rb").read()
    return base64.b64decode(_ROBOT_MESH_B64)

import base64
import io
import datetime
import textwrap

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Polygon
from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider, TextBox
from matplotlib import colors as _mcolors
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox, IdentityTransform

import queue
import threading
import time

sys.setswitchinterval(0.001)            # thread hitung tidak "menahan" GUI terlalu lama (default 5 ms)


# ---------------------------------------------------------------------------
# INFRASTRUKTUR RESPONS CEPAT
#   1. make_redraw : gambar ulang HANYA axes yang berubah (tombol/slider/kotak teks) dengan blit, bukan seluruh jendela
#      (redraw penuh jendela ini ~100-300 ms; satu axes kecil ~1 ms).
#   2. FastButton / FastTextBox : widget matplotlib asli memanggil canvas.draw() penuh (sinkron) saat kursor lewat,
#      saat mengetik, dan setiap TextBox.set_val -> inilah penyebab tombol/slider terasa "lambat".
#   3. JobRunner : tugas berat (Ziegler-Nichols, uji step, identifikasi, tuning) dijalankan di thread terpisah,
#      jendela tetap hidup; hasilnya dipasang ke GUI oleh thread utama.
# ---------------------------------------------------------------------------
class _EraseBg(Rectangle):
    """latar putih buram untuk axes widget yang isinya melebar keluar bbox (handle slider, label di kiri).
    Dipakai untuk menghapus gambar lama sebelum digambar ulang parsial; region() = area yang juga di-blit."""

    def __init__(self, ax, label=None, pad_pt=(0.0, 0.0)):
        super().__init__((0, 0), 1, 1, transform=IdentityTransform(), fc=T_BG, ec="none", zorder=-5, clip_on=False)
        self._ax, self._label, self._pad = ax, label, pad_pt
        ax.add_patch(self)
        ax._erase = self

    def region(self, renderer):
        bb, k = self._ax.bbox, self._ax.figure.dpi / 72.0
        x0, x1 = bb.x0 - self._pad[0] * k, bb.x1 + self._pad[0] * k
        y0, y1 = bb.y0 - self._pad[1] * k, bb.y1 + self._pad[1] * k
        lb = self._label
        if lb is not None and lb.get_visible() and lb.get_text():
            e = lb.get_window_extent(renderer)
            x0, x1, y0, y1 = min(x0, e.x0 - 2), max(x1, e.x1 + 2), min(y0, e.y0 - 1), max(y1, e.y1 + 1)
        return Bbox.from_extents(x0, y0, x1, y1)

    def draw(self, renderer):
        r = self.region(renderer)
        self.set_bounds(r.x0, r.y0, r.width, r.height)
        super().draw(renderer)


def make_redraw(fig):
    """kembalikan redraw(*axes): gambar ulang axes tersebut saja.  Sebelum jendela pernah tergambar -> tidak melakukan apa-apa
    (gambar pertama sudah menggambar semuanya).  Bila backend tidak mendukung blit -> draw_idle biasa."""
    st = {"shown": False}
    fig.canvas.mpl_connect("draw_event", lambda _e: st.__setitem__("shown", True))

    def redraw(*axs):
        if not st["shown"]:
            return
        c = fig.canvas
        try:
            if not getattr(c, "supports_blit", False):
                raise RuntimeError("no blit")
            r = c.get_renderer()
            for a in axs:
                a.draw_artist(a)
            for a in axs:
                er = getattr(a, "_erase", None)               # slider/TextBox: handle & label melebar keluar bbox axes
                c.blit(er.region(r) if er is not None else a.bbox)
        except Exception:  # noqa
            c.draw_idle()
    redraw.state = st
    return redraw


class FastButton(Button):
    """Button yang hanya menggambar ulang dirinya sendiri saat kursor masuk/keluar."""

    def __init__(self, *a, redraw=None, **k):
        super().__init__(*a, **k)
        self._rd = redraw
        self.label.set_color(T_INK)
        for sp_ in self.ax.spines.values():
            sp_.set_edgecolor(T_EDGE)

    def _motion(self, event):
        if self.ignore(event):
            return
        c = self.hovercolor if self.ax.contains(event)[0] else self.color
        if not _mcolors.same_color(c, self.ax.get_facecolor()):
            self.ax.set_facecolor(c)
            if self._rd is not None:
                self._rd(self.ax)


class FastTextBox(TextBox):
    """TextBox tanpa canvas.draw() penuh: semua gambar ulang dibatasi ke axes kotak itu sendiri."""

    def __init__(self, *a, redraw=None, **k):
        super().__init__(*a, **k)
        self._rd = redraw
        self.text_disp.set_color(T_INK)
        _EraseBg(self.ax, self.label)                     # label (di kiri kotak) ikut dihapus + digambar ulang bersama

    def _quiet(self, fn, *a, **k):
        c = self.ax.figure.canvas
        had, old = "draw" in c.__dict__, c.__dict__.get("draw")
        real = c.draw

        def stub(*_x, **_y):                              # gambar pertama kali tetap diizinkan (renderer belum ada)
            if getattr(c, "renderer", 1) is None:
                real()
        c.draw = stub
        try:
            return fn(*a, **k)
        finally:
            if had:
                c.draw = old
            else:
                del c.draw

    def _motion(self, event):
        if self.ignore(event):
            return
        c = self.hovercolor if self.ax.contains(event)[0] else self.color
        if not _mcolors.same_color(c, self.ax.get_facecolor()):
            self.ax.set_facecolor(c)
            if self._rd is not None:
                self._rd(self.ax)

    def _rendercursor(self):
        self._quiet(super()._rendercursor)
        if not self.capturekeystrokes:                    # nilai diubah lewat program (slider): jangan tampilkan kursor
            self.cursor.set_visible(False)
        if self._rd is not None:
            self._rd(self.ax)

    def stop_typing(self):
        self._quiet(super().stop_typing)
        if self._rd is not None:
            self._rd(self.ax)

    def set_val(self, val):
        self._quiet(super().set_val, val)


class JobRunner:
    """jalankan fungsi hitung berat di thread; callback 'done' dijalankan di thread GUI lewat poll()."""

    def __init__(self):
        self.q = queue.Queue()
        self.busy = None
        self.t0 = 0.0
        self.msg = ""

    def elapsed(self):
        return time.perf_counter() - self.t0

    def run(self, name, work, done, fail=None):
        if self.busy:
            return False
        self.busy, self.t0 = name, time.perf_counter()

        def target():
            try:
                res, err = work(), None
            except Exception as e:  # noqa
                res, err = None, e
            self.q.put((done, fail, res, err))
        threading.Thread(target=target, daemon=True).start()
        return True

    def poll(self):
        while True:
            try:
                done, fail, res, err = self.q.get_nowait()
            except queue.Empty:
                return
            self.busy = None
            try:
                if err is None:
                    done(res)
                elif fail is not None:
                    fail(err)
                else:
                    print("Tugas gagal:", repr(err))
            except Exception as e:  # noqa
                print("Callback tugas gagal:", repr(e))


RUNNER = JobRunner()

EL = math.radians(50)                  # elevasi kamera saat sprite dirender
sE, cE = math.sin(EL), math.cos(EL)
CAM = {"psi": math.radians(25)}
LIGHT = np.array([-0.35, -0.45, 0.82]); LIGHT /= np.linalg.norm(LIGHT)   # arah cahaya (kerangka dunia)
ROBOT_ANTIALIAS = True      # False = gambar robot lebih cepat (tepi bergerigi); ubah bila animasi terasa berat


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])      # a>0: titik atas bergerak ke +x (roda maju)

class RobotMesh:
    """Model CAD robot dalam bentuk mesh segitiga; roda & caster digerakkan dari keadaan Sim (roll_l, roll_r, roll_c, caster_phi)."""
    WHEEL_Z = R_WHEEL                   # tinggi pusat roda utama = jari-jari roda
    CASTER_Z = R_CASTER                 # tinggi pusat roda caster

    def __init__(self, b64):
        z = np.load(io.BytesIO(b64))
        self.g = {}
        for name in ("body", "wl", "wr", "cs", "cw"):
            V = z[name + "_V"].astype(np.float64) / 100.0 * 1e-3       # -> meter
            T = z[name + "_T"].astype(np.int64)
            C = z[name + "_C"].astype(np.float64) / 255.0
            N = z[name + "_N"].astype(np.float64) / 127.0
            B = z[name + "_B"].astype(np.float64) * 0.06            # bias urutan gambar (komponen di bawah chasis digambar lebih dulu)
            self.g[name] = (V[T], N, C, B)                             # (m,3,3), (m,3), (m,3), (m,)
        self.cw_c = np.array([CASTER_X, 0.0, self.CASTER_Z])
        self.piv = np.array([CASTER_X, 0.0, 0.0])
        self.n_tri = sum(len(v[1]) for v in self.g.values())

    def _affine(self, sim):
        R0 = _rz(sim.th); t0 = np.array([sim.x, sim.y, 0.0])
        out = {"body": (R0, t0)}
        for nm, sgn, roll in (("wl", +1, sim.roll_l), ("wr", -1, sim.roll_r)):
            c = np.array([0.0, sgn * WHEEL_Y, self.WHEEL_Z])
            Ry = _ry(roll)
            out[nm] = (R0 @ Ry, R0 @ (c - Ry @ c) + t0)
        Rs = _rz(sim.caster_phi)
        pv = self.piv
        out["cs"] = (R0 @ Rs, R0 @ (pv - Rs @ pv) + t0)
        Ry = _ry(sim.roll_c); c = self.cw_c
        Rw = Rs @ Ry
        out["cw"] = (R0 @ Rw, R0 @ ((pv - Rs @ pv) + Rs @ (c - Ry @ c)) + t0)
        return out

    def frame(self, sim, psi, light=None):
        """kembalikan (poligon layar (K,3,2), warna (K,3)), urut dari jauh ke dekat."""
        light = LIGHT if light is None else light
        cp, sp = math.cos(psi), math.sin(psi)
        tc = np.array([cE * sp, -cE * cp, sE])
        aff = self._affine(sim)
        PL = []
        for nm, (TV, N, C, B) in self.g.items():
            R, b = aff[nm]
            W = TV @ R.T + b                                           # (m,3,3) dunia
            Nw = N @ R.T
            xr = W[..., 0] * cp + W[..., 1] * sp
            yr = -W[..., 0] * sp + W[..., 1] * cp
            sx = xr
            sy = yr * sE + W[..., 2] * cE
            area = (sx[:, 1] - sx[:, 0]) * (sy[:, 2] - sy[:, 0]) - (sx[:, 2] - sx[:, 0]) * (sy[:, 1] - sy[:, 0])
            vis = area > 0
            dep = (-yr * cE + W[..., 2] * sE).mean(1) + B
            shade = 0.40 + 0.50 * np.clip(Nw @ light, 0, None) + 0.20 * np.clip(Nw @ tc, 0, None)
            col = np.clip(C * shade[:, None], 0, 1)
            P = np.stack([sx, sy], -1)
            PL.append((P[vis], col[vis], dep[vis]))
        P = np.concatenate([p[0] for p in PL]); Cc = np.concatenate([p[1] for p in PL]); D = np.concatenate([p[2] for p in PL])
        o = np.argsort(D)
        return P[o], Cc[o]


def proj(x, y, z=0.0, psi=None):
    psi = CAM["psi"] if psi is None else psi
    cp, sp = math.cos(psi), math.sin(psi)
    xr = x * cp + y * sp
    yr = -x * sp + y * cp
    return xr, yr * sE + z * cE, -yr * cE + z * sE        # layar-x, layar-y, kedekatan


def tocam(psi):
    cp, sp = math.cos(psi), math.sin(psi)
    return np.array([cE * sp, -cE * cp, sE])


def build_pieces(world, psi):
    """dinding sebagai kotak 3D, dipecah agar urutan gambar (depth) benar."""
    tc = tocam(psi)
    verts, cols, deps, xs_c = [], [], [], []
    for cx, cy, L, horiz in world.WALLS:
        piece = 0.15 if world.kind == "labirin" else 0.6
        n = max(1, int(round(L / piece)))
        step = L / n
        for i in range(n):
            a0 = -L / 2 + i * step
            a1 = a0 + step
            if horiz:
                x0, x1, y0, y1 = cx + a0, cx + a1, cy - T_WALL / 2, cy + T_WALL / 2
            else:
                x0, x1, y0, y1 = cx - T_WALL / 2, cx + T_WALL / 2, cy + a0, cy + a1
            H = H_WALL
            faces = [([(x0, y0, H), (x1, y0, H), (x1, y1, H), (x0, y1, H)], (0, 0, 1), (0.72, 0.62, 0.47)),
                     ([(x0, y0, 0), (x1, y0, 0), (x1, y0, H), (x0, y0, H)], (0, -1, 0), (0.60, 0.48, 0.34)),
                     ([(x0, y1, 0), (x1, y1, 0), (x1, y1, H), (x0, y1, H)], (0, 1, 0), (0.52, 0.42, 0.30))]
            if (not horiz) or i == 0:
                faces.append(([(x0, y0, 0), (x0, y1, 0), (x0, y1, H), (x0, y0, H)], (-1, 0, 0), (0.48, 0.38, 0.26)))
            if (not horiz) or i == n - 1:
                faces.append(([(x1, y0, 0), (x1, y1, 0), (x1, y1, H), (x1, y0, H)], (1, 0, 0), (0.48, 0.38, 0.26)))
            near = proj((x0 + x1) / 2, (y0 + y1) / 2, H / 2, psi)
            for v, nn, col in faces:
                if np.dot(nn, tc) <= 1e-6:
                    continue
                verts.append([proj(*p, psi)[:2] for p in v])
                cols.append(col)
                deps.append(near[2])
                xs_c.append(near[0])
    o = np.argsort(deps)
    return ([verts[i] for i in o], np.array(cols)[o] if cols else np.zeros((0, 3)),
            np.array(deps)[o], np.array(xs_c)[o])


# ---------------------------------------------------------------------------
# APLIKASI
# ---------------------------------------------------------------------------
import datetime
import textwrap

from matplotlib.patches import Rectangle

LAYOUT_TRACKS = ["Maze - start 1", "Maze - start 2", "Straight track (ZN test)"]
TRACK_LABELS = {"Maze 1": LAYOUT_TRACKS[0], "Maze 2": LAYOUT_TRACKS[1], "Straight (ZN test)": LAYOUT_TRACKS[2]}
_PW = list(POWER.keys())
POWER_LABELS = {"A 7.4V": _PW[0], "B 4S": _PW[1], "C 3S": _PW[2]}
RULE_LABELS = {"ZN classic": "ZN classic", "Some overshoot": "ZN some overshoot",
               "No overshoot": "ZN no overshoot", "Modified (recommended)": "ZN modified (recommended)"}
# ---- tema (sama dengan tab Kontrol Robot di wallfollower_app.py)
T_BG, T_EDGE, T_INK, T_MUTED = "#14171B", "#2C333B", "#E4E7EA", "#9AA3AD"
T_SURFACE, T_SOFT = "#1B2025", "#22282E"
B_DEF, B_HOV = "#262C33", "#303740"                 # tombol biasa
B_PRI, B_OK, B_WARN = "#20302E", "#1E2F24", "#332B1D"  # aksi utama / terapkan / hati-hati
C_TOG = "#2E4E49"                                   # sakelar aktif
C_ON, C_OFF, C_HOV = "#57A89D", B_DEF, B_HOV
BTN_INK = "#14181C"
C_MEAS, C_TRUE, C_SP, C_GOOD = "#6C93B5", "#8C949E", "#C97A7A", "#6FA37F"
C_ALT, C_OLD, C_BAD = "#C97A7A", "#7E8791", "#E08585"
TOG_ON, TOG_OFF = "●  ", "○  "           # tanda sakelar nyala / mati


def _apply_theme():
    plt.rcParams.update({
        "font.family": ["Bahnschrift", "DejaVu Sans"],
        "font.monospace": ["Consolas", "DejaVu Sans Mono"],
        "text.color": T_INK, "axes.labelcolor": T_MUTED, "axes.edgecolor": T_EDGE, "axes.titlecolor": T_INK,
        "xtick.color": T_MUTED, "ytick.color": T_MUTED, "grid.color": T_EDGE,
        "axes.facecolor": T_SURFACE, "figure.facecolor": T_BG, "savefig.facecolor": T_BG,
        "legend.facecolor": T_SURFACE, "legend.edgecolor": T_EDGE,
    })


def build_app():
    plt.rcParams["toolbar"] = "None"
    _apply_theme()
    ROB = RobotMesh(_mesh_bytes())
    P = default_params()                  # bawaan: dinding kanan, 15 cm, v0 = 0,20 m/s, PID hasil identifikasi
    link = MatlabLink()
    S = dict(world=World("labirin"), track=LAYOUT_TRACKS[0], follow=True, zoom=0.55, speed=1.0,
             p_only=False, Ku=None, Pu=None, status="Ready. Move a slider or press a button.",
             trail=deque(maxlen=6000), acc=0.0, rule="ZN modified (recommended)", running=True, W=1.0,
             t0=0.0, col0=0, logged=False)
    sim = Sim(S["world"], P)
    widgets = []
    RUN_LIMIT = 60.0                      # detik simulasi tanpa tabrakan = "Sukses"

    def new_run():
        """parameter berubah -> mulai penilaian lap baru."""
        S["t0"], S["col0"], S["logged"] = sim.t, sim.collisions, False

    def pose_for_track():
        tr = S["track"]
        if tr == LAYOUT_TRACKS[2]:
            return start_pose(P["wall"], setpoint_at(P.get("prof"), P["sp"], 0.0), 3.0)
        return labirin_start(P["wall"], 0 if tr == LAYOUT_TRACKS[0] else 1)

    def do_reset(*_):
        S["world"] = World("lurus" if S["track"] == LAYOUT_TRACKS[2] else "labirin")
        sim.world = S["world"]
        sim.reset(pose_for_track())
        sim.dFilt = sim.sp_now; sim.dPrev = sim.dFilt
        new_run()
        S["trail"].clear()
        rebuild_scene()
        S["status"] = "Reset."                  # semua yang berubah (adegan 3D, grafik, teks) adalah artist animasi

    # ------------------------------------------------------------------ figur & panel
    fig = plt.figure(figsize=(13.2, 7.1))
    redraw = make_redraw(fig)
    try:
        fig.canvas.manager.set_window_title("wallflower - 3D Simulation rev12 - PID, dynamic setpoint, identification, MATLAB")
    except Exception:  # noqa
        pass
    fig.patch.set_facecolor(T_BG)
    ax_bg = fig.add_axes([0, 0, 1, 1])
    ax_bg.set_xlim(0, 1); ax_bg.set_ylim(0, 1); ax_bg.axis("off")

    def panel(x, y, w, h, title):
        ax_bg.add_patch(Rectangle((x, y), w, h, fc=T_SURFACE, ec=T_EDGE, lw=0.8))
        ax_bg.text(x + 0.007, y + h - 0.010, title, fontsize=9.5, fontweight="bold", color=T_INK, va="top")

    def label(x, y, t, fs=7.6, color=T_MUTED):
        ax_bg.text(x, y, t, fontsize=fs, color=color, va="top")

    # kolom kiri
    panel(0.005, 0.490, 0.558, 0.505, "3D view (blue = robot trail; green / orange / purple = left / front / right sensor rays)")
    panel(0.005, 0.255, 0.558, 0.227, "Response plots")
    panel(0.005, 0.006, 0.558, 0.241, "Experiment history (click a row = load parameters)")
    # kolom tengah
    XM, WM = 0.569, 0.212
    panel(XM, 0.762, WM, 0.233, "Track & mode")
    panel(XM, 0.554, WM, 0.201, "PID parameters")
    panel(XM, 0.206, WM, 0.340, "Ziegler-Nichols")
    panel(XM, 0.006, WM, 0.192, "Control")
    # kolom kanan
    XR, WR = 0.787, 0.208
    panel(XR, 0.585, WR, 0.410, "Simulation parameters")
    panel(XR, 0.256, WR, 0.321, "Display")
    panel(XR, 0.006, WR, 0.242, "Status")

    ax = fig.add_axes([0.011, 0.496, 0.546, 0.469])
    ax.set_facecolor("#1A1F24")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_aspect("equal", adjustable="box")
    ax_d = fig.add_axes([0.050, 0.290, 0.228, 0.124])
    ax_u = fig.add_axes([0.332, 0.290, 0.224, 0.124])

    floor = Polygon([[0, 0]] * 4, closed=True, fc="#232A30", ec="none", zorder=1, animated=True)
    ax.add_patch(floor)
    grid = LineCollection([], colors="#2B333B", linewidths=0.6, zorder=1.5, animated=True)
    ax.add_collection(grid)
    far = PolyCollection([], zorder=2, linewidths=0.3, animated=True)
    near = PolyCollection([], zorder=6, linewidths=0.3, animated=True)
    ax.add_collection(far); ax.add_collection(near)
    trail_ln, = ax.plot([], [], color="#6C93B5", lw=1.6, zorder=3, animated=True)
    rob = PolyCollection([], zorder=4, linewidths=0.3 if ROBOT_ANTIALIAS else 0.0,
                         antialiaseds=ROBOT_ANTIALIAS, animated=True)       # robot 3D (mesh CAD)
    ax.add_collection(rob)
    ax.set_aspect("equal", adjustable="box")
    ray_cols = {"left": "#6FA37F", "front": "#C39A5E", "right": "#7E93B8"}
    rays = {k: ax.plot([], [], color=c, lw=1.6, zorder=5, solid_capstyle="round", animated=True)[0]
            for k, c in ray_cols.items()}
    hits = {k: ax.plot([], [], "o", color=c, ms=4, zorder=5, animated=True)[0] for k, c in ray_cols.items()}
    title = ax.text(0.012, 0.985, "", transform=ax.transAxes, va="top", fontsize=8.5, zorder=10, animated=True,
                    bbox=dict(boxstyle="round", fc=T_SURFACE, ec=T_EDGE, alpha=0.88))

    (ln_d,) = ax_d.plot([], [], color="#6C93B5", lw=1.4, label="measured (filtered)", animated=True)
    (ln_dt,) = ax_d.plot([], [], color="#8C949E", lw=1.0, label="actual distance", animated=True)
    (ln_sp,) = ax_d.plot([], [], color="#C97A7A", lw=1.2, ls="--", label="setpoint", animated=True)
    ax_d.set_title("Sensor-to-wall distance [cm] vs time [s]", fontsize=8)
    ax_d.set_xlim(-15, 0); ax_d.set_ylim(0, 40)
    ax_d.legend(loc="upper left", fontsize=6.5, ncol=3, handlelength=1.5); ax_d.grid(alpha=0.3); ax_d.tick_params(labelsize=7)
    (ln_u,) = ax_u.plot([], [], color="#6FA37F", lw=1.3, animated=True)
    ax_u.set_title("PID output u (+ = turn away from wall) vs time [s]", fontsize=8)
    ax_u.set_xlim(-15, 0); ax_u.set_ylim(-1.1, 1.1)
    ax_u.grid(alpha=0.3); ax_u.tick_params(labelsize=7)

    def mtext(rect, tx, ty, **kw):
        """teks di axes kecil sendiri (latar putih seperti panel).  Teks animasi TIDAK boleh berada di ax_bg:
        blit akan memulihkan seluruh jendela setiap frame sehingga tombol/slider tertimpa gambar lama."""
        a = fig.add_axes(rect)
        a.set_xticks([]); a.set_yticks([]); a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_navigate(False)
        for sp_ in a.spines.values():
            sp_.set_visible(False)
        a.set_facecolor(T_SURFACE)
        return a.text((tx - rect[0]) / rect[2], (ty - rect[1]) / rect[3], "", fontsize=7.6, family="monospace",
                      va="top", animated=True, clip_on=True, **kw)

    t_pid = mtext([XM + 0.004, 0.556, WM - 0.008, 0.049], XM + 0.008, 0.597)
    t_zn = mtext([XM + 0.004, 0.208, WM - 0.008, 0.052], XM + 0.008, 0.262)
    t_stat = mtext([XR + 0.004, 0.008, WR - 0.008, 0.209], XR + 0.008, 0.215)

    # ------------------------------------------------------------------ scene
    def view_bounds():
        if S["world"].kind == "labirin":
            return [(-1.55, -1.55), (1.55, -1.55), (1.55, 1.55), (-1.55, 1.55)]
        L2 = S["world"].length / 2
        return [(-L2, -0.9), (L2, -0.9), (L2, 0.9), (-L2, 0.9)]

    def following():
        return S["follow"] or S["world"].kind == "lurus"

    def ratio():
        bb = ax.get_position(original=True)
        return (bb.height * fig.get_figheight()) / (bb.width * fig.get_figwidth())

    def map_center_W():
        psi = CAM["psi"]
        pts = np.array([proj(x, y, 0, psi)[:2] for x, y in view_bounds()])
        c = pts.mean(0)
        W = max(np.ptp(pts[:, 0]) / 2 + 0.1, (np.ptp(pts[:, 1]) / 2 + 0.25) / ratio())
        return c, W

    def apply_limits():
        W = S["zoom"] if following() else map_center_W()[1]
        S["W"] = W
        r = ratio()
        ax.set_xlim(-W, W)
        ax.set_ylim(-W * r, W * r)

    def centre():
        if following():
            gx, gy, _ = proj(sim.x, sim.y, 0.0, CAM["psi"])
            return np.array([gx, gy])
        return map_center_W()[0]

    def rebuild_scene():
        psi = CAM["psi"]
        verts, cols, deps, xs_c = build_pieces(S["world"], psi)
        S["V"] = np.array(verts) if len(verts) else np.zeros((0, 4, 2))
        S["pieces"] = (cols, deps, xs_c)
        S["floor"] = np.array([proj(x, y, 0, psi)[:2] for x, y in view_bounds()])
        lines = []
        if S["world"].kind == "labirin":
            for g in np.arange(-1.5, 1.51, 0.5):
                lines.append([proj(g, -1.5, 0, psi)[:2], proj(g, 1.5, 0, psi)[:2]])
                lines.append([proj(-1.5, g, 0, psi)[:2], proj(1.5, g, 0, psi)[:2]])
        else:
            L2 = S["world"].length / 2
            for g in np.arange(-L2, L2 + 0.01, 1.0):
                lines.append([proj(g, -0.8, 0, psi)[:2], proj(g, 0.8, 0, psi)[:2]])
            for g in (-0.4, 0.0, 0.4):
                lines.append([proj(-L2, g, 0, psi)[:2], proj(L2, g, 0, psi)[:2]])
        S["grid"] = np.array(lines)
        apply_limits()

    def draw_scene():
        psi = CAM["psi"]
        c = centre()
        cols, deps, xs_c = S["pieces"]
        floor.set_xy(S["floor"] - c)
        grid.set_segments(S["grid"] - c)
        xs, ys, dr = proj(sim.x, sim.y, 0.03, psi)
        W = S["W"]
        if len(deps):
            k = int(np.searchsorted(deps, dr))
            sel = np.abs(xs_c - xs) < (W * 1.35 + 0.4)
            idx = np.arange(len(deps))
            for coll, ii in ((far, idx[(idx < k) & sel]), (near, idx[(idx >= k) & sel])):
                coll.set_verts(list(S["V"][ii] - c))
                coll.set_facecolor(cols[ii] if len(ii) else "none")
                coll.set_edgecolor(cols[ii] if len(ii) else "none")
        Pm, Cm = ROB.frame(sim, psi)                                          # mesh robot + roda berputar
        rob.set_verts(Pm - c)
        rob.set_facecolor(Cm); rob.set_edgecolor(Cm)
        if S["trail"]:
            tr = np.array(S["trail"])
            sx, sy, _ = proj(tr[:, 0], tr[:, 1], 0.0, psi)
            trail_ln.set_data(sx - c[0], sy - c[1])
        else:
            trail_ln.set_data([], [])
        for nme, ln in rays.items():
            h = sim.hit.get(nme)
            if h is None:
                ln.set_data([], []); hits[nme].set_data([], []); continue
            px, py, an, r = h
            qx, qy = px + r * math.cos(an), py + r * math.sin(an)
            x1, y1, _ = proj(px, py, SENS_Z, psi)
            x2, y2, _ = proj(qx, qy, SENS_Z, psi)
            ln.set_data([x1 - c[0], x2 - c[0]], [y1 - c[1], y2 - c[1]])
            hits[nme].set_data([x2 - c[0]], [y2 - c[1]])

    def live_osc():
        t = np.array(sim.hist["t"]); d = np.array(sim.hist["dtrue"]) - np.array(sim.hist["sp"])
        if len(t) < 40:
            return "oscillation: (not enough data)"
        m = t > t[-1] - 14
        tt, dd = t[m], d[m]
        zc = [tt[i] for i in range(1, len(dd)) if dd[i - 1] < 0 <= dd[i]]
        amp = (dd.max() - dd.min()) / 2
        per = f"{np.mean(np.diff(zc)):.2f} s" if len(zc) >= 3 else "-"
        return f"oscillation: A={amp:4.1f} cm  T={per}"

    def eff_gains():
        return (P["kp"], 0.0, 0.0) if S["p_only"] else (P["kp"], P["ki"], P["kd"])

    def update_panels():
        h = sim.hist
        t = np.array(h["t"])
        if len(t) >= 2:
            m = t >= t[-1] - 15
            tr = t[m] - t[-1]
            ln_d.set_data(tr, np.array(h["d"])[m])
            ln_dt.set_data(tr, np.array(h["dtrue"])[m])
            ln_sp.set_data(tr, np.array(h["sp"])[m])
            ln_u.set_data(tr, np.array(h["u"])[m])
        kp, ki, kd = eff_gains()
        Ti = f"{kp / ki:.2f} s" if ki > 1e-9 else "infinite"
        Td = kd / kp if kp > 1e-9 else 0.0
        t_pid.set_text(f"Ki=Kp/Ti, Kd=Kp*Td\nTi = {Ti}    Td = {Td:.3f} s")
        zn = f"Ku = {S['Ku']:.4f}   Pu = {S['Pu']:.2f} s" if S["Ku"] else "Ku / Pu: not found yet"
        t_zn.set_text(zn + "\n" + live_osc())
        ks = math.sin(P["ang"]) if P["ksens"] is None else P["ksens"]
        msg = S["status"] + (f"  [{RUNNER.elapsed():.0f} s]" if RUNNER.busy else "")
        st = "\n".join(textwrap.wrap("> " + msg, 40))
        t_stat.set_text(
            f"t = {sim.t:6.1f} s  mode: {sim.mode.split(' (')[0]}\n"
            f"d_filter = {sim.dFilt:5.1f} cm  sp={sim.sp_now:4.1f}\n"
            f"front    = {min(sim.fFilt, 999):5.1f} cm\n"
            f"u = {sim.u:+.3f}   collisions = {sim.collisions}\n"
            f"RMS error = {sim.rms:4.2f} cm  max {sim.max_err:4.1f}\n"
            f"Kp={kp:.4f} Ki={ki:.4f} Kd={kd:.4f}\n"
            f"K sens={ks:.3f}  v0={v0_of_base(P['base'], P['power']):.2f} m/s\n"
            f"setpoint: {P['prof'].get('kind', 'Constant')}\n" + st)
        title.set_text(f"{S['track']}  |  wall {'LEFT' if P['wall'] > 0 else 'RIGHT'}  |  power {P['power'][:1]}")

    def flash_status(msg):
        """pesan status langsung tampil pada frame animasi berikutnya (<= 33 ms), tanpa redraw penuh."""
        S["status"] = msg

    def job(name, msg, work, done):
        """jalankan 'work' (hitung berat, TANPA menyentuh matplotlib) di thread; 'done(hasil)' dijalankan di thread GUI."""
        def fail(e):
            S["status"] = f"{name} failed: {e}"
        if not RUNNER.run(name, work, done, fail):
            S["status"] = f"Still running '{RUNNER.busy}' ({RUNNER.elapsed():.0f} s). Please wait."
            return False
        S["status"] = msg
        return True

    # ------------------------------------------------------------------ widget
    def mk_slider(px, pw, y, lab, lo, hi, v0, fmt):
        a = fig.add_axes([px + 0.072, y, pw - 0.072 - 0.052, 0.019])
        s = Slider(a, lab, lo, hi, valinit=v0, valfmt=fmt, color=C_ON)
        s.label.set_fontsize(8)
        s.valtext.set_visible(False)                      # nilai ditampilkan di kotak isian (bisa diketik)
        s.drawon = False                                  # tanpa draw_idle() penuh; gambar ulang slider saja (di bawah)
        _EraseBg(a, s.label, pad_pt=(7.0, 3.0))           # Slider memakai axis off + handle melebar -> hapus gambar lama
        tb = FastTextBox(fig.add_axes([px + pw - 0.050, y - 0.001, 0.044, 0.021]), "", initial=fmt % v0,
                         color=T_SURFACE, hovercolor=B_HOV, redraw=redraw)
        tb.text_disp.set_fontsize(8)
        lock = {"busy": False}

        def from_slider(v):
            if lock["busy"]:
                return
            lock["busy"] = True
            try:
                tb.set_val(fmt % v)
            finally:
                lock["busy"] = False

        def from_box(txt):
            if lock["busy"]:
                return
            try:
                v = float(txt.replace(",", ".").replace("x", "").strip())
            except ValueError:
                from_slider(s.val)                        # input tidak valid -> kembalikan nilai lama
                return
            v = max(v, 0.0) if s.valmin >= 0 else v
            if v < s.valmin or v > s.valmax:              # di luar jangkauan slider -> lebarkan jangkauan
                s.valmin, s.valmax = min(s.valmin, v), max(s.valmax, v)
                s.ax.set_xlim(s.valmin, s.valmax)
            lock["busy"] = True
            try:
                s.set_val(v)
                tb.set_val(fmt % v)
            finally:
                lock["busy"] = False

        s.on_changed(from_slider)
        s.on_changed(lambda _v: redraw(s.ax, tb.ax))      # kotak teks di sebelahnya tumpang-tindih dengan handle
        tb.on_submit(from_box)
        widgets.extend([s, tb])
        return s

    s_kp = mk_slider(XM, WM, 0.693, "Kp", 0.0, 0.6, P["kp"], "%.4f")
    s_ki = mk_slider(XM, WM, 0.653, "Ki", 0.0, 0.5, P["ki"], "%.4f")
    s_kd = mk_slider(XM, WM, 0.613, "Kd", 0.0, 0.1, P["kd"], "%.4f")
    s_base = mk_slider(XR, WR, 0.912, "Base speed", 0.05, 0.95, P["base"], "%.2f")
    s_sp = mk_slider(XR, WR, 0.854, "Setpoint cm", 8.0, 30.0, P["sp"], "%.1f")
    s_noise = mk_slider(XR, WR, 0.796, "Noise cm", 0.0, 1.5, P["noise"], "%.2f")
    s_bias = mk_slider(XR, WR, 0.738, "Motor bias %", 0.0, 15.0, P["bias"], "%.1f")
    s_ang = mk_slider(XR, WR, 0.680, "Sensor angle", 30.0, 80.0, math.degrees(P["ang"]), "%.1f")
    s_speed = mk_slider(XR, WR, 0.622, "Simulation speed", 0.25, 8.0, 1.0, "%.2fx")
    s_yaw = mk_slider(XR, WR, 0.520, "Rotate camera", 0.0, 360.0, math.degrees(CAM["psi"]), "%.0f")
    s_zoom = mk_slider(XR, WR, 0.465, "Zoom (m)", 0.2, 3.0, S["zoom"], "%.2f")

    def on_slider(_=None):
        P["kp"], P["ki"], P["kd"] = s_kp.val, s_ki.val, s_kd.val
        if S["p_only"]:                                   # mode 'Hanya P': Ki & Kd tetap 0
            P["ki"] = P["kd"] = 0.0
        P["base"], P["sp"] = s_base.val, s_sp.val
        P["noise"], P["bias"] = s_noise.val, s_bias.val
        P["ang"] = math.radians(s_ang.val)
        sim.iTerm = 0.0
        new_run()

    def on_view(_=None):
        S["speed"] = s_speed.val
        S["zoom"] = s_zoom.val
        apply_limits()

    def on_yaw(_=None):
        CAM["psi"] = math.radians(s_yaw.val)
        rebuild_scene()

    for s_ in (s_kp, s_ki, s_kd, s_base, s_sp, s_noise, s_bias, s_ang):
        s_.on_changed(on_slider)
    s_speed.on_changed(on_view); s_zoom.on_changed(on_view)
    s_yaw.on_changed(on_yaw)

    def mk_btn(rect, text, cb, color=B_DEF, fs=8.5):
        b = FastButton(fig.add_axes(rect), text, color=color, hovercolor=B_HOV, redraw=redraw)
        b.label.set_fontsize(fs)
        b.on_clicked(cb)
        widgets.append(b)
        return b

    def mk_group(x, y, w, h, labels, active, cb, gap=0.004, cols=None):
        """pilihan tunggal berupa deret tombol (pengganti radio button)."""
        cols = cols or len(labels)
        rows = math.ceil(len(labels) / cols)
        cw = (w - gap * (cols - 1)) / cols
        ch = (h - gap * (rows - 1)) / rows
        btns = {}

        def paint(sel):
            for k, b in btns.items():
                col = C_ON if k == sel else C_OFF
                b.color = col; b.hovercolor = C_HOV if k != sel else col
                b.ax.set_facecolor(col)
                b.label.set_fontweight("bold" if k == sel else "normal")
                b.label.set_color(BTN_INK if k == sel else T_INK)

        def make(k, rect):
            b = FastButton(fig.add_axes(rect), k, color=C_OFF, hovercolor=C_HOV, redraw=redraw)
            b.label.set_fontsize(7.8)

            def click(_e, k=k):
                paint(k); redraw(*[x.ax for x in btns.values()])      # warna tombol langsung berubah (instan)
                cb(k)
            b.on_clicked(click)
            btns[k] = b; widgets.append(b)

        for i, k in enumerate(labels):
            r_, c_ = divmod(i, cols)
            make(k, [x + c_ * (cw + gap), y + h - (r_ + 1) * ch - r_ * gap, cw, ch])
        paint(active)
        return btns

    def mk_toggle(rect, text, state, cb):
        b = FastButton(fig.add_axes(rect), "", color=C_OFF, hovercolor=C_HOV, redraw=redraw)
        b.label.set_fontsize(7.8)
        st = {"on": state}

        def paint():
            col = C_TOG if st["on"] else C_OFF
            b.color = col; b.hovercolor = col; b.ax.set_facecolor(col)
            b.label.set_text((TOG_ON if st["on"] else TOG_OFF) + text)

        def click(_e):
            st["on"] = not st["on"]; paint(); redraw(b.ax); cb(st["on"])
        b.on_clicked(click)
        paint(); widgets.append(b)
        return b

    # --- Lintasan & mode
    label(XM + 0.008, 0.958, "Track")
    mk_group(XM + 0.007, 0.906, WM - 0.014, 0.034, list(TRACK_LABELS),
             "Maze 1", lambda k: (S.__setitem__("track", TRACK_LABELS[k]), do_reset()))
    label(XM + 0.008, 0.896, "Wall side followed")
    mk_group(XM + 0.007, 0.846, WM - 0.014, 0.034, ["Left", "Right"], "Right",
             lambda k: (P.__setitem__("wall", 1 if k == "Left" else -1), do_reset()))
    label(XM + 0.008, 0.836, "Motor power (A: 7.4V LM2596 | B: 4S | C: 3S 11.1V)")
    mk_group(XM + 0.007, 0.787, WM - 0.014, 0.034, list(POWER_LABELS), "A 7.4V",
             lambda k: (P.__setitem__("power", POWER_LABELS[k]), new_run()))

    # --- Ziegler-Nichols
    def do_zn(_):
        Q = dict(P); Q["kp"] = 0.01                       # salinan parameter: thread tidak ikut berubah saat slider digeser

        def done(res):
            if res is None:
                S["status"] = "Ku not found (stable up to Kp = 4)."
            else:
                S["Ku"], S["Pu"] = res
                S["status"] = f"Ku={res[0]:.4f}, Pu={res[1]:.2f} s. Choose a rule, then press Apply."
        job("Find Ku & Pu", "Searching Ku & Pu (P control only, straight track) ...",
            lambda: zn_search(Q, log=None, kp_start=0.02, kp_max=4.0), done)

    def set_slider(s, v):
        s.set_val(float(min(max(v, s.valmin), s.valmax)))

    def do_apply(_):
        if not S["Ku"] or not S["Pu"]:
            S["status"] = "Find Ku & Pu first."
            return
        kp, ki, kd, Ti, Td = zn_gains(S["Ku"], S["Pu"], S["rule"])
        S["p_only"] = False
        ptog.set_state(False)
        for s_, v in ((s_kp, kp), (s_ki, ki), (s_kd, kd)):
            set_slider(s_, v)
        P["kp"], P["ki"], P["kd"] = kp, ki, kd
        S["status"] = f"{S['rule']}: Kp={kp:.4f}  Ti={Ti:.2f}s  Td={Td:.3f}s"
        sim.iTerm = 0.0

    mk_btn([XM + 0.008, 0.458, WM - 0.016, 0.042], "Find Ku & Pu (automatic ZN)", do_zn, B_PRI)
    label(XM + 0.008, 0.451, "Tuning rule")
    mk_group(XM + 0.007, 0.362, WM - 0.014, 0.075, list(RULE_LABELS), "Modified (recommended)",
             lambda k: S.__setitem__("rule", RULE_LABELS[k]), cols=2)
    mk_btn([XM + 0.008, 0.312, WM - 0.016, 0.042], "Apply ZN to Kp / Ki / Kd", do_apply, B_OK)

    class _PT:
        pass
    ptog = _PT()

    def _p_cb(on):
        S["p_only"] = on
        if on:
            P["ki"] = P["kd"] = 0.0
        else:
            P["ki"], P["kd"] = s_ki.val, s_kd.val
    pbtn = mk_toggle([XM + 0.008, 0.272, WM - 0.016, 0.032], "P only (manual ZN)", False, _p_cb)

    def _set_state(on):
        pbtn.label.set_text((TOG_ON if on else TOG_OFF) + "P only (manual ZN)")
        col = C_TOG if on else C_OFF
        pbtn.color = col; pbtn.hovercolor = col; pbtn.ax.set_facecolor(col)
        redraw(pbtn.ax)
    ptog.set_state = _set_state

    # --- Kontrol
    def toggle_run(_):
        S["running"] = not S["running"]
        b_run.label.set_text("Start" if not S["running"] else "Pause")
        redraw(b_run.ax)
    b_run = mk_btn([XM + 0.008, 0.128, 0.093, 0.032], "Pause", toggle_run)
    mk_btn([XM + 0.111, 0.128, 0.093, 0.032], "Reset", do_reset)

    def push(_):
        sim.th += math.radians(25)
    mk_btn([XM + 0.111, 0.090, 0.093, 0.032], "Push 25\u00b0", push, B_WARN)

    def do_step(_):
        Q = dict(P, noise=P["noise"])
        kp_, ki_, kd_ = eff_gains()                       # gain yang dipakai uji (ikut tercatat di riwayat)

        def done(r):
            add_record("Step", r["result"], dref=5.0, os_=r["os"], ts=r["ts"], osc=r["osc"], gains=(kp_, ki_, kd_))
            os_txt = "-" if r["os"] is None else f"{r['os']:.1f}%"
            S["status"] = f"Step test: {r['result']}  OS={os_txt}  Ts={r['ts']:.2f}s  Osc={r['osc']}"
        job("Step test", "Step test: setpoint +5 cm on straight track ...", lambda: step_test(Q, dref=5.0), done)
    mk_btn([XM + 0.008, 0.090, 0.093, 0.032], "PID step test", do_step, B_PRI)

    def print_gain(_):
        kp, ki, kd = eff_gains()
        txt_ = f"float Kp = {kp:.4f}f, Ki = {ki:.4f}f, Kd = {kd:.4f}f;"
        print("\n// salin ke wall_follower_pid.ino\n" + txt_ +
              f"\nfloat baseDuty = {P['base']:.2f}f;\nfloat setpointCm = {P['sp']:.1f}f;")
        S["status"] = "Gains printed in terminal: " + txt_

    def save_png(_):
        name = datetime.datetime.now().strftime("wallfollower_%Y%m%d_%H%M%S.png")
        snapshot(name, dpi=110)
        S["status"] = f"Image saved: {name}"
    mk_btn([XM + 0.008, 0.052, 0.093, 0.032], "Print gains", print_gain)
    mk_btn([XM + 0.111, 0.052, 0.093, 0.032], "Save PNG", save_png)

    def apply_gains(kp, ki, kd):
        S["p_only"] = False
        ptog.set_state(False)
        for s_, v in ((s_kp, kp), (s_ki, ki), (s_kd, kd)):
            set_slider(s_, v)
        P["kp"], P["ki"], P["kd"] = kp, ki, kd
        sim.iTerm = 0.0
        new_run()
        S["status"] = f"PID applied: Kp={kp:.4f} Ki={ki:.4f} Kd={kd:.4f}"

    def open_panel2(_=None):
        f2 = S.get("fig2")
        if f2 is not None and plt.fignum_exists(f2.number):
            f2.canvas.manager.show() if hasattr(f2.canvas.manager, "show") else None
            return
        ctx = dict(P=P, S=S, sim=sim, do_reset=do_reset, apply_gains=apply_gains, add_record=add_record,
                   flash=flash_status, link=link)
        S["fig2"] = build_panel2(ctx)
        plt.show(block=False)
    mk_btn([XM + 0.008, 0.012, WM - 0.016, 0.032], "Setpoint / Identification / MATLAB panel >>", open_panel2, B_PRI, fs=8)

    # --- Tampilan
    def _follow(on):
        S["follow"] = on; apply_limits()
    mk_toggle([XR + 0.008, 0.405, WR - 0.016, 0.033], "Camera follows robot", True, _follow)
    mk_toggle([XR + 0.008, 0.362, WR - 0.016, 0.033], "Outer corner (arc)", True, lambda on: (P.__setitem__("lost", on), new_run()))
    mk_toggle([XR + 0.008, 0.319, WR - 0.016, 0.033], "Anti-stuck (reverse)", True, lambda on: (P.__setitem__("escape", on), new_run()))
    mk_toggle([XR + 0.008, 0.276, WR - 0.016, 0.033], "K sensor = 0.707 (old)", False,
              lambda on: (P.__setitem__("ksens", 0.707 if on else None), new_run()))

    # ------------------------------------------------------------------ riwayat percobaan
    HIST, HS, ROWS = [], dict(off=0, sel=None), 7
    h_art = []
    ax_h = fig.add_axes([0.010, 0.010, 0.548, 0.196])
    ax_h.set_xlim(0, 1); ax_h.set_ylim(ROWS + 1, 0)
    ax_h.set_xticks([]); ax_h.set_yticks([]); ax_h.set_facecolor(T_SURFACE)       # latar putih buram (bukan axis off)
    for sp_ in ax_h.spines.values():
        sp_.set_visible(False)
    HCOLS = [("#", 0.025, "center"), ("Type", 0.065, "left"), ("Kp", 0.235, "right"), ("Ki", 0.345, "right"),
             ("Kd", 0.455, "right"), ("dRef", 0.545, "right"), ("OS%", 0.635, "right"), ("Ts", 0.725, "right"),
             ("Osc", 0.795, "right"), ("Result", 0.835, "left")]
    ax_sc = fig.add_axes([0.33, 0.2255, 0.128, 0.020])           # axes kecil untuk teks "a-b / n (scroll)"
    ax_sc.set_xticks([]); ax_sc.set_yticks([]); ax_sc.set_xlim(0, 1); ax_sc.set_ylim(0, 1); ax_sc.set_navigate(False)
    for sp_ in ax_sc.spines.values():
        sp_.set_visible(False)
    ax_sc.set_facecolor(T_SURFACE)
    t_scroll = ax_sc.text(1.0, 0.5, "", fontsize=7.6, color=T_MUTED, ha="right", va="center")

    # artist tabel dibuat SEKALI lalu dipakai ulang (dulu: hapus + buat ~80 teks setiap refresh)
    for name, x, ha in HCOLS:
        ax_h.text(x, 0.5, name, ha=ha, va="center", fontsize=8, family="monospace", fontweight="bold", color=T_INK)
    ax_h.plot([0, 1], [1.0, 1.0], color=T_EDGE, lw=0.8)
    h_sel = ax_h.add_patch(Rectangle((0, 1), 1, 1, fc="#243A37", ec="none", zorder=0, visible=False))
    h_cells = [[ax_h.text(x, r + 1.5, "", ha=ha, va="center", fontsize=8, family="monospace", visible=False)
                for (name, x, ha) in HCOLS] for r in range(ROWS)]

    def refresh_hist():
        n = len(HIST)
        HS["off"] = max(0, min(HS["off"], max(0, n - ROWS)))
        off = HS["off"]
        h_sel.set_visible(False)
        for r in range(ROWS):
            row = h_cells[r]
            if off + r >= n:
                for t_ in row:
                    t_.set_visible(False)
                continue
            idx = off + r
            h = HIST[idx]
            if HS["sel"] == idx:
                h_sel.set_xy((0, r + 1)); h_sel.set_visible(True)
            vals = [str(idx + 1), h["kind"], f"{h['kp']:.4f}", f"{h['ki']:.4f}", f"{h['kd']:.4f}",
                    "-" if h["dref"] is None else f"{h['dref']:.0f}",
                    "-" if h["os"] is None else f"{h['os']:.1f}",
                    f"{h['ts']:.2f}", "-" if h["osc"] is None else str(h["osc"]), h["result"]]
            good = h["result"] in ("Success", "Stable")
            for (name, x, ha), t_, v in zip(HCOLS, row, vals):
                t_.set_text(v); t_.set_visible(True)
                if name == "Result":
                    t_.set_color(C_GOOD if good else C_BAD); t_.set_fontweight("bold")
                else:
                    t_.set_color(T_INK)
        t_scroll.set_text(f"{off + 1 if n else 0}-{off + min(ROWS, n - off)} / {n}  (scroll)" if n else "empty")
        redraw(ax_h, ax_sc)

    def add_record(kind, result, dref=None, os_=None, ts=0.0, osc=None, gains=None):
        kp, ki, kd = gains if gains is not None else eff_gains()
        HIST.append(dict(kind=kind, kp=kp, ki=ki, kd=kd, dref=dref,
                         os=None if os_ is None else float(os_), ts=float(ts), osc=osc, result=result,
                         base=P["base"], sp=P["sp"]))
        HS["off"] = max(0, len(HIST) - ROWS); HS["sel"] = None
        refresh_hist()

    def load_record(idx):
        h = HIST[idx]
        S["p_only"] = False
        ptog.set_state(False)
        for s_, v in ((s_kp, h["kp"]), (s_ki, h["ki"]), (s_kd, h["kd"]), (s_base, h["base"]), (s_sp, h["sp"])):
            set_slider(s_, v)
        P["kp"], P["ki"], P["kd"] = h["kp"], h["ki"], h["kd"]
        HS["sel"] = idx
        S["status"] = f"Loaded #{idx + 1}: Kp={h['kp']:.4f} Ki={h['ki']:.4f} Kd={h['kd']:.4f}"
        refresh_hist()

    def on_click(ev):
        if ev.inaxes is ax_h and ev.ydata is not None:
            r = int(ev.ydata) - 1
            idx = HS["off"] + r
            if 0 <= r < ROWS and idx < len(HIST):
                load_record(idx)

    def on_scroll(ev):
        if ev.inaxes in (ax_h,):
            HS["off"] += -1 if ev.button == "up" else 1
            refresh_hist()

    def clear_hist(_):
        HIST.clear(); HS["off"] = 0; HS["sel"] = None
        refresh_hist()
    mk_btn([0.468, 0.2225, 0.088, 0.022], "Clear history", clear_hist, fs=7.5)
    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("scroll_event", on_scroll)
    refresh_hist()

    def check_lap():
        if S["logged"] or S["track"] == LAYOUT_TRACKS[2]:
            return
        el = sim.t - S["t0"]
        if sim.collisions > S["col0"] and el > 0.3:
            S["logged"] = True
            add_record("Lap", "Collision", ts=el)
        elif el >= RUN_LIMIT:
            S["logged"] = True
            add_record("Lap", "Success", ts=el)

    # ------------------------------------------------------------------ animasi
    def tick(_=None):
        RUNNER.poll()                                     # pasang hasil tugas latar belakang (ZN, uji step, ...)
        if S["running"]:
            P["running"] = True
            S["acc"] += S["speed"] * 0.04
            n = int(S["acc"] / DT)
            S["acc"] -= n * DT
            for _i in range(min(n, 60)):
                sim.step()
                if sim.k % 5 == 0:
                    S["trail"].append((sim.x, sim.y))
            check_lap()
        draw_scene()
        update_panels()
        return animated

    animated = [floor, grid, far, near, trail_ln, rob, title, ln_d, ln_dt, ln_sp, ln_u,
                t_pid, t_zn, t_stat] + list(rays.values()) + list(hits.values())

    def snapshot(path, dpi=70):
        for a_ in animated:
            a_.set_animated(False)
        fig.savefig(path, dpi=dpi)
        for a_ in animated:
            a_.set_animated(True)

    rebuild_scene()
    do_reset()
    anim = FuncAnimation(fig, tick, interval=33, blit=True, cache_frame_data=False)
    fig._anim = anim

    # Perbaikan tampilan beku: blit menyimpan gambar latar (termasuk slider & tabel riwayat) hanya sekali.
    # Setiap selesai redraw penuh, buang cache itu supaya latar baru (slider, riwayat, tombol) ikut tampil.
    def _refresh_blit_bg(_ev=None):
        c = getattr(anim, "_blit_cache", None)
        if c is not None:
            c.clear()
    fig.canvas.mpl_connect("draw_event", _refresh_blit_bg)
    fig._widgets = widgets
    fig._parts = dict(snapshot=snapshot, sim=sim, P=P, S=S, tick=tick, do_reset=do_reset, do_zn=do_zn,
                      do_apply=do_apply, s_kp=s_kp, s_yaw=s_yaw, flash=flash_status, open_panel2=open_panel2,
                      apply_gains=apply_gains)
    return fig




# ---------------------------------------------------------------------------
# JENDELA 2 :  SETPOINT DINAMIS  -  IDENTIFIKASI SISTEM  -  TUNING DARI MODEL  -  MATLAB
# ---------------------------------------------------------------------------
HERE = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))   # versi .exe: simpan di sebelah .exe
EXCHANGE = os.path.join(HERE, "matlab_exchange")


def build_panel2(ctx):
    """ctx: P, S, sim, do_reset, apply_gains(kp,ki,kd), add_record, flash, link"""
    P = ctx["P"]
    fig2 = plt.figure(figsize=(12.8, 7.3))
    try:
        fig2.canvas.manager.set_window_title("Dynamic setpoint, system identification & MATLAB")
    except Exception:  # noqa
        pass
    fig2.patch.set_facecolor(T_BG)
    redraw2 = make_redraw(fig2)
    bg = fig2.add_axes([0, 0, 1, 1]); bg.set_xlim(0, 1); bg.set_ylim(0, 1); bg.axis("off")
    W2 = []                                                      # jaga referensi widget
    ST = dict(kind=P["prof"].get("kind", "Constant"), amp=P["prof"].get("amp", 4.0), period=P["prof"].get("period", 16.0),
              t0=P["prof"].get("t0", 3.0), csv=None, motor=None, lat=None, tune=None, mres=None, status="")

    def panel(x, y, w, h, title):
        bg.add_patch(Rectangle((x, y), w, h, fc=T_SURFACE, ec=T_EDGE, lw=0.8))
        bg.text(x + 0.007, y + h - 0.010, title, fontsize=9.5, fontweight="bold", color=T_INK, va="top")

    def txt(x, y, s="", fs=7.4):
        return bg.text(x, y, s, fontsize=fs, family="monospace", va="top", color=T_INK)

    def btn(rect, text, cb, color=B_DEF, fs=8.2):
        b = FastButton(fig2.add_axes(rect), text, color=color, hovercolor=B_HOV, redraw=redraw2)
        b.label.set_fontsize(fs); b.on_clicked(cb); W2.append(b)
        return b

    def slider(x, w, y, lab, lo, hi, v0, fmt, cb):
        s = Slider(fig2.add_axes([x + 0.105, y, w - 0.105 - 0.045, 0.018]), lab, lo, hi, valinit=v0, valfmt=fmt, color=C_ON)
        s.label.set_fontsize(7.8); s.valtext.set_fontsize(7.8)
        s.on_changed(cb); W2.append(s)                    # teks nilai slider ada di luar axes -> pakai draw_idle bawaan
        return s

    def wrap(s, n):
        return "\n".join(sum([textwrap.wrap(l, n) or [""] for l in s.split("\n")], []))

    def status(msg, full=True):
        ST["status"] = msg
        t_status.set_text(wrap("> " + msg, 50))
        if full:
            fig2.canvas.draw_idle()                       # draw_idle digabung oleh backend; tidak memblokir
        else:
            redraw2(ax_status)                            # hanya kotak status (hitung detik tugas panjang)

    def job2(name, msg, work, done):
        """tugas berat di thread (lihat JobRunner); 'work' tidak boleh menyentuh matplotlib, 'done' boleh."""
        def fail(e):
            ST["job_msg"] = None
            status(f"{name} failed: {e}")

        def done_(res):
            ST["job_msg"] = None
            done(res)
        if not RUNNER.run(name, work, done_, fail):
            status(f"Still running '{RUNNER.busy}' ({RUNNER.elapsed():.0f} s). Please wait.")
            return False
        ST["job_msg"], ST["job_sec"] = msg, 0
        status(msg)
        return True

    def poll2():
        RUNNER.poll()
        if RUNNER.busy and ST.get("job_msg"):
            sec = int(RUNNER.elapsed())
            if sec > ST.get("job_sec", 0):
                ST["job_sec"] = sec
                status(f"{ST['job_msg']}  [{sec} s]", full=False)
    tm2 =fig2.canvas.new_timer(interval=60)              # jendela 2 tidak punya animasi: timer sendiri untuk hasil tugas
    tm2.add_callback(poll2)
    tm2.start()
    fig2.canvas.mpl_connect("close_event", lambda _e: tm2.stop())
    fig2._timer = tm2

    # ------------------------------------------------------------------ 1. profil setpoint
    X1, W1 = 0.005, 0.325
    panel(X1, 0.385, W1, 0.610, "1. Setpoint profile (does not have to be a straight line)")
    btns = {}

    def paint_kind():
        for k, b in btns.items():
            col = C_ON if k == ST["kind"] else C_OFF
            b.color = col; b.hovercolor = col if k == ST["kind"] else C_HOV
            b.ax.set_facecolor(col)
            b.label.set_fontweight("bold" if k == ST["kind"] else "normal")
            b.label.set_color(BTN_INK if k == ST["kind"] else T_INK)
        t_help.set_text(wrap(PROFILE_HELP[ST["kind"]], 52))

    def pick(k):
        ST["kind"] = k; paint_kind(); preview(); fig2.canvas.draw_idle()

    bw, bh, gx = (W1 - 0.014 - 0.008) / 3, 0.036, 0.004
    for i, k in enumerate(PROFILE_KINDS):
        r_, c_ = divmod(i, 3)
        b = FastButton(fig2.add_axes([X1 + 0.007 + c_ * (bw + gx), 0.905 - r_ * (bh + gx) - bh + 0.036, bw, bh]), k,
                       color=C_OFF, hovercolor=C_HOV, redraw=redraw2)
        b.label.set_fontsize(8); b.on_clicked(lambda _e, k=k: pick(k)); btns[k] = b; W2.append(b)
    t_help = txt(X1 + 0.008, 0.771, "", 7.4)

    def on_prof(_=None):
        ST["amp"], ST["period"], ST["t0"] = s_amp.val, s_per.val, s_t0.val
        preview(); fig2.canvas.draw_idle()

    s_amp = slider(X1, W1, 0.715, "Amplitude cm", 0.5, 12.0, ST["amp"], "%.1f", on_prof)
    s_per = slider(X1, W1, 0.680, "Period/duration s", 1.0, 60.0, ST["period"], "%.1f", on_prof)
    s_t0 = slider(X1, W1, 0.645, "Start t0 s", 0.0, 20.0, ST["t0"], "%.1f", on_prof)
    csv_box = FastTextBox(fig2.add_axes([X1 + 0.045, 0.600, W1 - 0.045 - 0.095, 0.026]), "CSV ", initial="profile.csv",
                          color=T_SURFACE, hovercolor=B_HOV, redraw=redraw2)
    csv_box.label.set_fontsize(7.8); csv_box.text_disp.set_fontsize(7.8); W2.append(csv_box)

    def load_csv(_e):
        try:
            ST["csv"] = load_profile_csv(csv_box.text.strip())
            pick("Custom")
            status(f"CSV profile loaded: {len(ST['csv'][0])} points, duration {ST['csv'][0][-1]:.0f} s.")
        except Exception as e:  # noqa
            status(f"CSV failed to load: {e}")
    btn([X1 + W1 - 0.090, 0.599, 0.083, 0.028], "Load CSV", load_csv, fs=7.8)

    ax_pv = fig2.add_axes([X1 + 0.040, 0.455, W1 - 0.055, 0.120])
    ax_pv.tick_params(labelsize=7); ax_pv.grid(alpha=0.3)
    ax_pv.set_title("Setpoint preview [cm] vs time [s]", fontsize=8)
    (ln_pv,) = ax_pv.plot([], [], color=C_ALT, lw=1.4)

    def cur_prof():
        pr = dict(DEFAULT_PROF, kind=ST["kind"], amp=ST["amp"], period=ST["period"], t0=ST["t0"])
        if ST["kind"] == "Custom" and ST["csv"] is not None:
            pr["custom"] = ST["csv"]
        return pr

    def preview():
        tmax = 120.0 if not (ST["kind"] == "Custom" and ST["csv"] is not None) else float(ST["csv"][0][-1])
        t = np.linspace(0, tmax, 900)
        y = setpoint_series(cur_prof(), P["sp"], t)
        ln_pv.set_data(t, y)
        ax_pv.set_xlim(0, tmax); ax_pv.set_ylim(min(y.min(), P["sp"]) - 2, max(y.max(), P["sp"]) + 2)

    def apply_prof(_e=None):
        P["prof"] = cur_prof()
        ctx["do_reset"]()
        status(f"Profile '{ST['kind']}' applied: base setpoint {P['sp']:.1f} cm, amplitude {ST['amp']:.1f} cm. Simulation reset.")
    btn([X1 + 0.007, 0.392, W1 - 0.014, 0.034], "Use this profile & reset simulation (main window)", apply_prof, B_OK)

    # ------------------------------------------------------------------ 2. identifikasi motor
    X2, W2w = 0.336, 0.325
    panel(X2, 0.535, W2w, 0.460, "2. Motor identification")
    ax_m = fig2.add_axes([X2 + 0.040, 0.750, W2w - 0.055, 0.165])
    ax_m.tick_params(labelsize=7); ax_m.grid(alpha=0.3)
    ax_m.set_title("u -> wheel speed: measured vs ARX model (PRBS)", fontsize=8)
    (ln_mw,) = ax_m.plot([], [], color=C_OLD, lw=0.9, label="measured (tacho + noise)")
    (ln_mm,) = ax_m.plot([], [], color=C_ALT, lw=1.3, label="first-order model")
    ax_m.legend(fontsize=6.5, loc="lower right"); ax_m.set_xlabel("t [s]", fontsize=7); ax_m.set_ylabel("rad/s", fontsize=7)
    t_motor = txt(X2 + 0.008, 0.700, "", 7.0)

    def do_motor(_e):
        Pc = dict(P)                                      # salinan: thread tidak terpengaruh slider
        job2("Identify motor", "Motor identification: u staircase + PRBS, IV estimator ...",
             lambda: identify_motor(Pc), show_motor)

    def show_motor(r):
        ST["motor"] = r
        n = min(len(r["t_dyn"]), 900)
        ln_mw.set_data(np.array(r["t_dyn"][:n]) - r["t_dyn"][0], r["w_dyn"][:n])
        ln_mm.set_data(np.array(r["t_dyn"][:n]) - r["t_dyn"][0], r["w_model"][:n])
        ax_m.relim(); ax_m.autoscale_view()
        tr = r["truth"]
        t_motor.set_text(
            "Model: Omega(s)/U(s) = a / (tau s + 1)\n"
            f"a   = {r['a']:6.2f} rad/s per u   (actual in simulation {tr['a']:.2f})\n"
            f"b   = {r['b']:6.2f} rad/s         (actual {tr['b']:.2f})  <- dead-zone offset\n"
            f"tau = {r['tau']:6.3f} s            (actual {tr['tau']:.3f})\n"
            f"simulation fit = {r['fit']:.1f} %\n"
            f"K = {r['K_per_V']:.2f} rad/s per V   (report model: {r['K_per_V_report']:.2f})\n"
            f"dominant tau of report model = {r['tau_report']:.3f} s  (assumption)\n"
            "Note: on the real robot, measure w with a tachometer/video\n"
            "(HC-SR04 cannot measure w).")
        status("Motor identification complete.")
    btn([X2 + 0.165, 0.958, W2w - 0.172, 0.026], "Identify motor", do_motor, B_PRI)

    # ------------------------------------------------------------------ 3. identifikasi lateral
    panel(X2, 0.006, W2w, 0.521, "3. Lateral identification")
    s_T = slider(X2, W2w, 0.455, "Duration s", 40.0, 150.0, 90.0, "%.0f", lambda v: None)
    s_A = slider(X2, W2w, 0.423, "Excitation cm", 1.0, 6.0, 3.0, "%.1f", lambda v: None)
    s_B = slider(X2, W2w, 0.391, "Bit width s", 2.0, 8.0, 4.0, "%.1f", lambda v: None)
    ax_l = fig2.add_axes([X2 + 0.040, 0.245, W2w - 0.055, 0.115])
    ax_l.tick_params(labelsize=7); ax_l.grid(alpha=0.3)
    ax_l.set_title("PID -> wall distance: closed-loop cross-validation", fontsize=8)
    (ln_ly,) = ax_l.plot([], [], color=C_OLD, lw=0.9, label="measured")
    (ln_lm,) = ax_l.plot([], [], color=C_ALT, lw=1.3, label="model ARX")
    (ln_ls,) = ax_l.plot([], [], color=C_MEAS, lw=1.0, ls="--", label="setpoint")
    ax_l.legend(fontsize=6.5, loc="upper right", ncol=3); ax_l.set_xlabel("t [s]", fontsize=7); ax_l.set_ylabel("cm", fontsize=7)
    t_lat = txt(X2 + 0.008, 0.196, "", 6.9)

    def do_lat(_e):
        Pc, kw = dict(P), dict(T=s_T.val, amp=s_A.val, bit=s_B.val)
        job2("Lateral identification", "Lateral experiment: straight track, PID active, PRBS setpoint (a few seconds) ...",
             lambda: identify_lateral(Pc, **kw), show_lat)

    def show_lat(r):
        ST["lat"] = r; ST["tune"] = None
        if not r["ok"]:
            t_lat.set_text(wrap(r["reason"], 62)); status("Lateral identification failed: " + r["reason"]); return
        v = r["val"]
        if v:
            tt = np.array(v["t"])
            ln_ly.set_data(tt, v["y"]); ln_lm.set_data(tt, v["y_model"]); ln_ls.set_data(tt, v["sp"])
            ax_l.relim(); ax_l.autoscale_view()
        m = r["model"]
        fmt = lambda a: " ".join(f"{x:+.3f}" for x in a)
        ps = "  ".join(f"{p[0]:+.2f}" + (f"{p[1]:+.2f}j" if abs(p[1]) > 1e-6 else "") for p in r["poles_s"])
        tried = " ".join(f"{tuple(t['order'])}:{t['fit_cl']:.0f}%" for t in r["tried"] if t["fit_cl"] is not None)
        t_lat.set_text(wrap(
            f"ARX({m['na']},{m['nb']},{m['nk']})  Ts={r['Ts']:.3f} s  N={r['n']}  estimator IV (setpoint)\n"
            f"A(z): 1 {fmt(m['a'])}\nB(z): {fmt(m['b'])}   offset c={m['c']:+.3f}\n"
            f"s-poles [rad/s]: {ps}\n"
            + (f"tau lag motor+EMA ~ {r['tau_est']:.2f} s\n" if r["tau_est"] else "")
            + f"1-step fit = {r['fit_1step']:.1f} %    closed-loop (validation) fit = {r['fit_cl']:.1f} %\n"
            f"order candidates: {tried}\n"
            f"cruise speed v0 = {r['v0']:.3f} m/s   PID gains during test: {P['kp']:.3f}/{P['ki']:.3f}/{P['kd']:.3f}\n"
            "", 60))
        status("Lateral identification complete. Next: PID tuning from model (right column).")
    btn([X2 + 0.165, 0.487, W2w - 0.172, 0.028], "Lateral identification (PRBS)", do_lat, B_PRI)

    # ------------------------------------------------------------------ 4. tuning dari model
    X3, W3 = 0.667, 0.328
    panel(X3, 0.470, W3, 0.525, "4. PID tuning from the identified model")
    ax_t = fig2.add_axes([X3 + 0.040, 0.690, W3 - 0.055, 0.170])
    ax_t.tick_params(labelsize=7); ax_t.grid(alpha=0.3)
    ax_t.set_title("+3 cm step response: model prediction vs actual simulator", fontsize=8)
    (ln_tp,) = ax_t.plot([], [], color=C_ALT, lw=1.3, label="model prediction")
    (ln_tr,) = ax_t.plot([], [], color=C_MEAS, lw=1.3, label="simulator (new PID)")
    (ln_to,) = ax_t.plot([], [], color=C_OLD, lw=1.0, ls=":", label="simulator (old PID)")
    ax_t.legend(fontsize=6.5, loc="lower right"); ax_t.set_xlabel("t since step [s]", fontsize=7); ax_t.set_ylabel("cm", fontsize=7)
    t_tune = txt(X3 + 0.008, 0.625, "", 7.0)

    def do_tune(_e):
        if not ST["lat"] or not ST["lat"]["ok"]:
            status("Run lateral identification first."); return
        Pc, lat = dict(P), ST["lat"]

        def work():
            tn_ = tune_from_model(Pc, lat)
            return tn_, step_test(dict(Pc), dref=3.0, t_step=2.0)
        job2("Tuning from model", "Searching Kp, Ki, Kd on the model (ITAE + overshoot + robustness test) ...", work, show_tune)

    def show_tune(res):
        tn, old = res
        ST["tune"] = tn
        t = np.array(tn["t"]) - 2.0
        ln_tp.set_data(t, np.array(tn["y"]) - 15.0)
        ax_t.set_xlim(-1, 20)
        if old.get("t") is not None:
            ln_to.set_data(old["t"], np.array(old["y"]) - old["sp0"])
        ax_t.relim(); ax_t.autoscale_view(); ax_t.set_xlim(-1, 20)
        t_tune.set_text(wrap(
            f"PID from model tuning:\n  Kp = {tn['kp']:.4f}   Ki = {tn['ki']:.4f}   Kd = {tn['kd']:.4f}\n"
            f"prediction: overshoot {tn['os_pred']:.1f} %   Ts(5%) {tn['ts_pred']:.1f} s\n"
            f"old PID ({P['kp']:.3f}/{P['ki']:.3f}/{P['kd']:.3f}) in simulator: {old['result']}, "
            f"OS={'-' if old['os'] is None else format(old['os'], '.1f')} %  Ts={old['ts']:.1f} s\n"
            "Press 'Apply & test' to set the gains and verify them\nin the nonlinear simulator (dead-zone, noise, saturation).", 58))
        status("Model tuning complete.")

    def do_apply_tune(_e):
        tn = ST["tune"]
        if not tn:
            status("Compute tuning first."); return
        ctx["apply_gains"](tn["kp"], tn["ki"], tn["kd"])
        Pc, g = dict(P), (tn["kp"], tn["ki"], tn["kd"])

        def done(r):
            ctx["add_record"]("ID-tune", r["result"], dref=3.0, os_=r["os"], ts=r["ts"], osc=r["osc"], gains=g)
            if r.get("t") is not None:
                ln_tr.set_data(r["t"], np.array(r["y"]) - r["sp0"])
                ax_t.relim(); ax_t.autoscale_view(); ax_t.set_xlim(-1, 20)
            status(f"PID applied. Simulator step test: {r['result']}  OS={'-' if r['os'] is None else format(r['os'], '.1f')} %  "
                   f"Ts={r['ts']:.2f} s  oscillation={r['osc']}")
        job2("New PID step test", "PID applied. Testing step in nonlinear simulator ...",
             lambda: step_test(dict(Pc), dref=3.0, t_step=2.0), done)
    btn([X3 + 0.007, 0.935 - 0.030, 0.150, 0.030], "Compute PID from model", do_tune, B_PRI)
    btn([X3 + 0.165, 0.935 - 0.030, W3 - 0.172, 0.030], "Apply & test step", do_apply_tune, B_OK)


    # ------------------------------------------------------------------ 5. MATLAB
    panel(X1, 0.006, W1, 0.371, "5. MATLAB integration")
    t_ml = txt(X1 + 0.008, 0.150, "", 7.0)

    def _data_work(Pc, kw):
        """(thread) lengkapi data identifikasi yang belum ada: kembalikan (lat, motor, lat_baru?, motor_baru?)."""
        lat0, mot0 = ST["lat"], ST["motor"]
        lat = lat0 if (lat0 is not None and lat0["ok"]) else identify_lateral(Pc, **kw)
        mot = mot0 if mot0 is not None else identify_motor(Pc)
        return lat, mot, lat is not lat0, mot is not mot0

    def _data_show(lat, mot, new_lat, new_mot):
        """(GUI) tampilkan data yang baru dihitung; True bila data lateral valid."""
        if new_mot:
            show_motor(mot)
        if new_lat:
            show_lat(lat)
        return bool(lat and lat["ok"])

    def _mot_pack(m):
        return dict(t=m["t"], u=m["u"], w=m["w"], h=m["h"], t_static=m["t_static"])

    def do_export(_e):
        Pc, kw = dict(P), dict(T=s_T.val, amp=s_A.val, bit=s_B.val)

        def work():
            lat, mot, nl, nm = _data_work(Pc, kw)
            out = export_exchange(EXCHANGE, lat["exp"], _mot_pack(mot), Pc) if lat["ok"] else None
            return lat, mot, nl, nm, out

        def done(res):
            lat, mot, nl, nm, out = res
            if not _data_show(lat, mot, nl, nm) or out is None:
                return
            status("Exported to " + EXCHANGE + " : " + ", ".join(os.path.basename(v) for v in out.values())
                   + ".  In MATLAB run  wf_main  (matlab/ folder).")
        job2("Export data", "Preparing identification data, then exporting ...", work, done)

    def do_connect(_e):
        job2("Connect MATLAB", "Connecting to MATLAB (may take tens of seconds) ...", ctx["link"].connect,
             lambda res: status(("MATLAB: " if res[0] else "MATLAB not connected - ") + res[1]))

    def do_send(_e):
        Pc, kw, link = dict(P), dict(T=s_T.val, amp=s_A.val, bit=s_B.val), ctx["link"]

        def work():
            if link.eng is None:
                ok, msg = link.connect()
                if not ok:
                    return None, msg
            lat, mot, nl, nm = _data_work(Pc, kw)
            if not lat["ok"]:
                return (lat, mot, nl, nm), None
            e = lat["exp"]
            return (lat, mot, nl, nm), link.run_pipeline(e["t"], e["sp"], e["uc"], e["y"], lat["Ts"], Pc, _mot_pack(mot))

        def done(res):
            data, out = res
            if data is None:
                status("MATLAB not connected - " + str(out)); return
            if not _data_show(*data):
                return
            show_matlab(out)

        job2("Send to MATLAB", "Sending data to MATLAB and running wf_matlab_pipeline ...", work, done)

    def show_matlab(res):
        ST["mres"] = res
        pid = res.get("pid", {})
        mot = res.get("motor", {})
        lat = res.get("lateral", {})
        t_ml.set_text(wrap(
            f"MATLAB results ({res.get('toolboxes', 'base')}):\n"
            f"  motor: K={mot.get('K', float('nan')):.2f}  tau={mot.get('tau', float('nan')):.3f} s\n"
            f"  lateral: CL fit={lat.get('fit_cl', float('nan')):.1f} %  order={lat.get('order')}\n"
            f"  PID ({pid.get('method', '?')}): Kp={pid.get('Kp', float('nan')):.4f} Ki={pid.get('Ki', float('nan')):.4f} "
            f"Kd={pid.get('Kd', float('nan')):.4f}\n  predicted OS={pid.get('os', float('nan')):.1f} %  Ts={pid.get('ts', float('nan')):.1f} s",
            62))
        status("MATLAB results received. Press 'Apply MATLAB PID' to set them.")

    def do_load(_e):
        p = os.path.join(EXCHANGE, "wf_result.json")
        try:
            show_matlab(read_matlab_result(p))
        except Exception as ex:  # noqa
            status(f"Cannot read {p}: {ex}")

    def do_apply_matlab(_e):
        r = ST["mres"]
        if not r or "pid" not in r:
            status("No MATLAB results yet."); return
        g = r["pid"]
        gg = (float(g["Kp"]), float(g["Ki"]), float(g["Kd"]))
        ctx["apply_gains"](*gg)
        Pc = dict(P)

        def done(rr):
            ctx["add_record"]("MATLAB", rr["result"], dref=3.0, os_=rr["os"], ts=rr["ts"], osc=rr["osc"], gains=gg)
            status(f"MATLAB PID applied. Simulator step test: {rr['result']}  OS={'-' if rr['os'] is None else format(rr['os'], '.1f')} %  Ts={rr['ts']:.2f} s")
        job2("MATLAB PID step test", "MATLAB PID applied. Testing step in simulator ...",
             lambda: step_test(dict(Pc), dref=3.0, t_step=2.0), done)

    ml_cap = "available" if matlab_engine_available() else "NOT installed (file mode still works)"
    bg.text(X1 + 0.008, 0.338, f"matlab.engine: {ml_cap}", fontsize=7.4, va="top", color=T_MUTED)
    bh2, y0 = 0.034, 0.283
    btn([X1 + 0.007, y0, 0.155, bh2], "Export data (CSV/JSON/MAT)", do_export)
    btn([X1 + 0.169, y0, W1 - 0.176, bh2], "Connect MATLAB", do_connect)
    btn([X1 + 0.007, y0 - 0.040, 0.155, bh2], "Send & run in MATLAB", do_send, B_PRI)
    btn([X1 + 0.169, y0 - 0.040, W1 - 0.176, bh2], "Load wf_result.json", do_load)
    btn([X1 + 0.007, y0 - 0.080, W1 - 0.014, bh2], "Apply PID from MATLAB & test step", do_apply_matlab, B_OK)
    bg.text(X1 + 0.008, 0.172, "MATLAB -> Python: in MATLAB wf_py_call('id_lateral') (see matlab/README.md)",
            fontsize=6.8, va="top", color=T_MUTED)

    # ------------------------------------------------------------------ 6. perbandingan dengan model laporan
    panel(X3, 0.006, W3, 0.455, "Comparison with report model (assumptions)")
    rm = report_model()
    base_txt = (
        "DC motor (report, ASSUMED parameters):\n"
        f"  poles Gm(s)   : {rm['motor_poles'][0]:.2f}, {rm['motor_poles'][1]:.0f} rad/s\n"
        f"  dominant tau  : {rm['tau_dom']:.3f} s     K_dc = {rm['Kdc']:.2f} rad/s/V\n"
        "Plant order-4: Gp = -B / (s^2 (D2 s^2 + D1 s + D0))\n"
        f"  B = {rm['B']:.6f}   D2 = {rm['D2']:.2e}\n  D1 = {rm['D1']:.2e}   D0 = {rm['D0']:.5f}\n"
        "PID pole-placement (numeric recomputation):\n"
        f"  Kp = {rm['Kp']:.3f}  Ki = {rm['Ki']:.3f}  Kd = {rm['Kd']:.4f}\n"
        f"  p4 = {rm['p4']:.0f} rad/s  (unrealistic)\n"
        "  (report: coefficient s = 9.05e-4; correct multiplication\n   result = 9.005e-4 -> Kp 20.27 not 20.37)\n"
        "  units: error [m] -> voltage difference [V],\n  NOT firmware units (cm -> PWM)\n"
        "Therefore report gains cannot be used directly on ESP32;\n"
        "use the identification result here (units cm -> u) or\n"
        "scale: Kp_fw = Kp * (V per u) / 100.")
    bg.text(X3 + 0.008, 0.425, base_txt, fontsize=7.3, family="monospace", va="top", color=T_INK)

    ax_status = fig2.add_axes([X3 + 0.004, 0.009, W3 - 0.008, 0.105])      # kotak status sendiri -> bisa digambar parsial
    ax_status.set_xticks([]); ax_status.set_yticks([]); ax_status.set_xlim(0, 1); ax_status.set_ylim(0, 1)
    ax_status.set_navigate(False); ax_status.set_facecolor(T_SURFACE)
    for sp_ in ax_status.spines.values():
        sp_.set_visible(False)
    t_status = ax_status.text(0.0 + 0.004 / (W3 - 0.008), 0.005 / 0.105, "", fontsize=7.4, family="monospace", va="bottom",
                              color="#3A2222", clip_on=True)
    paint_kind(); preview()
    fig2._widgets = W2
    fig2._st = ST
    fig2._acts = dict(do_motor=do_motor, do_lat=do_lat, do_tune=do_tune, do_apply_tune=do_apply_tune, do_export=do_export,
                      apply_prof=apply_prof, pick=pick, status=status)
    return fig2


# ---------------------------------------------------------------------------
# MESH ROBOT (WallFollower_Assembly_rev13.step; dibuat oleh step_to_mesh.py)
# ---------------------------------------------------------------------------
_ROBOT_MESH_B64 = """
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
5Iycl+NyVs7LSTku1+SsXJVrcl7Oyj25KnfknlyTq/JE7sgjeSL35I68kkfyQl7JE3kkX+WFfJGv8kpeSBT9IpE0in6VL/JdEmh8/S7x9Zu8kW/yWt7Id/km
z+S1PJVn8kZey315Kv/JfXkmT+WG/CfX5Ybcl//kolyXC3JRbsh1OSkX5ISclItyQU7JMTkjP+Wj/JYf8lki6g+JqOH1rTyUH/JDwqvrD3FVfStn5Iq8lX/k
lLyVU3JG3sq/8o+8lR+i+ls+ynP5Lc/lrfyWt0L6SX4J9LiclrMSScNpBL0ppuH0poTTSHpTRE1vCqtoJP0iL+SmvJBHclMi6Qv5IFDWD8J6Uz7IJ4HelEdy
R27KHbkqN+Wy3JabclseyE15IB/kppyWy3JTrspZuSln5bR8k/gapCfkgpyTdxJdo+o7iaqR9Z3E1Oh6SWJrTL0kcTW2XpKY+k4eyzt5KZfktXyTSxKkcfWS
fJMgvSR//rskT+W1XJLHclcuyXX5Ty7Jf/JULskFuS6X5JxckK8SRaPpSTkvF+WWxNF4ekvi6Xt5Lwn0u9ySWBpHb0kMjaXv5bu8kVvyRp7JLXkfGL+Sr3JL
omkMvSVfJZrekifySm7JM7kvt+S+3JBbck3uyS25J0/klpyXa3JLbgT2uijnJYn+FtIk+lN+SxJNpD+loiZR0uT6VlSTK+lbSa4VlTSlqrqm1OSqmlpdw2tq
TamuaTW8RtS0mlrDazpNqxE1vUbSCJpP02sETaMRNJym0XwaQVNpODVNpWk0nKZQU9EUmkpNk6koazJNoaJJlRWaVJMpa2KF/pLEmlShhTSxJtJCmkgLaikt
qCW1lBbSglpZS2olrayltKTW1kpaS2trZa2kTbSWNtYmWltraWttrK20tTbRxtpZW2kn7ayttZVm0MgaVfNrBo2qmTWqRtfMml+jalaNrjE1q2bW6JpdY2ps
za5ZNabm1NgaV3Nqdo2tuTSuBmkuzalxNY8GaXzNo7k0SNtpG22q7bSTttF22kU7aSNtp021njbVOlpPG2lTraZVtLRW0zpaRatpPa2j+bWaltYiWkLTaREt
rSW0iObX0ppBi2g6za0J9L3k1vcST3NrXk2gBTS3xtMcGk/jaA4toPE0m8bRWJpNc2gczaKxNIZm0WwaSzNpDI2mmTSLxtCMGk2jaEbNpNE0o6bXwlpUC2sZ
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
pbCklsRSWBpLGngaKcwtvJl91x/6S7/rF/2hn/WLftd3+kU/6zt9r1/0nb7S9/pMnwdu72N9ro/0sT7T3/pYH2lKS2XhLJmlspSWzJJbKktkyS2ZJbLEltwS
WXxLbHEsrsW3OBbT4loMi2lxLKrFtBgW1aJZTItqkSyaiaWzPzc7vbllCNzhjIG+Ystk6SyT/dZ0JpbZ0ltmc0tvvzWLZbAsxpbB3LJaRstqYhmtmTW3EGtm
IdbUGllTa2iNrJk1tXrW0OpaPWtkDa2W1bWaVsvqWV2rZjWtqlWzWlbTKllVq2iVrJpVtXJW0cpaOatkFa2UlbWSVsrKWVkrZiWtqBWzolbQilkpK2mFrJgV
tPxWKMCCls9yW/4A81kuy265A8xl2Sy7ZbMcltOyWw7LazkDzGF5rIDlDTCPBVsBC7bCVsQKBFjYilsJK2LFrYyVCLC4lbYKVibA0lbeqliFAMtbZathVQKs
bNWtjtUIsLrVtgZWJ8DaVt+aWH1rbE2sgdW35tbYQqy5NbHGVsIKWBHLbdktp+W2nJbXclteK2C5rYCVsBpWxipYDatgVayQ5bfc1sBqWB0rZcWskJWy3FbC
Slkhy23VrJKVs2pWzkpZNSthZayaNbAmVs3KWA2rZjWsgdWz5tbM6lkza2T1rJZVs3rWxJpbPatmTay4FbZgy2U5LJvlsjyWw3JZsOWxXFbcgq26lbfSVt0q
W3kraLksn9W32lbdSlpBK2olrbjlspKWywpaVStrFa2qlbSyVtVKW3Grao2tvlW16lbaqlp9q251ramFWF1raE2trlW1mlbXQqyx1bXGVtVKWAsrZS2smpWy
qtbSSlpLK24lra/1tB7WwfoG2MO6WCvrYq2tlXWwLtbGWllr62itrZN1tDbW2kKtk/W0UOtonayvhVpP62OdrZe1tc7Wx9pae+ts7ay9tbWu1s3aW1drb+2s
u/W2btbdullX6269rLf1sV7W3dpaB2tlfayDtbV21tZaWTtrZW2so3W1dtbR2lkb62sdrI/1tT7W3UKtu3W1UOtqHS3U+lp362ytrYt1tvbW2npZF+thvayz
dbFO1t66WSdrbe2tp/W2XtbTelkP62ndrLf1tE7WzWbaHJtl02ymzbJRNsvCbJRNs1k22EZZmPW3MBtg/W2whVk/628DbKANsEE20PrZABtig2yoDbGBNsjG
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
VssKWSuLZYWsk7WyRFbIYlnk9xbJElksa2S5rJY1skiWyzpZLWtlnayR1bJMVnmG7IWcsEpWylJZJitltSz1HStls6yXbbJR1stm2SnbZL1slY2yWXb79W7Z
Kptlk2yQ7bJFNsgm2SU7ZLvsku2yQbbIJtkhW2WXbJCtslt2yUbZKhtkvd9bLxtlg+yULbJDdsp62SK7ZYfskt2yU3bIZtnuGbIXcsJ22SabZLNskx2yyXds
k8NyQA7JYTkoB2S/7JM9sl/2yF7ZL4dkn+yXw3JI9soeOSB75YAclCNyQU7IRTkiJ+SSHJGTsk8uy0k5KlfklFyVo3JKrslROS0H5LqclhuyX87IMbnpeUvO
ym05JmfljhyUc3Jc7nrek/NyX47LeTkkD+SCPJAT/pyHclEeygG5KCflkVySR3JILskheSyX5bGclMuyR57IFXkip/z5T+WqPJV9clVOyzO5Js9kj1yTPfJc
rstzOS3X5Yy8kBvyQg7LDTksL+WmvJQzclMOyiu5Ja/krL/ja7ktr+Ww3JZz8kbuyBvZK3dkr7yVu/JWzsld2S/v5J68k/P+7n/Lfflb9sp9+SCf5F/5IJ/l
k/wj7+U/+Uf+k4/yXj7Jf/Je/vX1j/JZ/pHPvvuL/Cdf5KPv+iqf5at88rvf5L18k3+9810+yHf5Rz7Ibwmtv+S3hNHQ+lN+yB/5KX8klP6Q0PpHfsgvCamH
0jD6U8JoSHdY/SNhNZSGdIXTMBpOQ/vd8PpDwusv7wT6WwL9Kb8lgkKdRlBTqKooqSopq6pTUdUI6pSVFMoKNSWN6I1IKhpZWU2jaATfHVUjalSFRlTSaBpJ
o6loJDWNrpE1ukbQyKoaQ6NoDGWNogk0rsbXBBpP42ocja0xNY7G1FgaR+NrbI2jCTS+xtKYGldjaVyNpzE1vsbVmBrb1+NpAo2lCTSOptCkmlxTaDJNqkk0
sSbUJJpQE2kSTa6JNYmm0OSaSBNqUk2kSTWZJtTkmlQTamJfT6YpNJGm0CSaQdNqes2g6TStptHUmlLTaEpNpWk0vabWNJpB02sqTalpNZWm1XSaUtNrWk2p
qX09nWbQVJpB02gOzarZNYdm06yaRTNrRs2iGTWTZtHsmlmzaA7Nrpk0o2bVTJpVs2lGza5ZNaNm9vVsmkMzaQ7Novk0p+bVfJpLc2oBza+5tYDm1jxaQPNq
fi2g+TSv5tHcmlPzaE7NpcU0r+bUEppb82s+Lam5NI+W1gJaUMtqUS2rObWo5tZyWlTLaUEtqjm1vBbT8lpQi2khraDFtYLm1+KaVytqca2ohbS45tdKWkIr
aSEtoYW1spbUyppLS2phraKltIrm0VKaS6tqKa2qhbWUFtFqWlqraQEtrUW0upbR6ppPy2gBraFltIYW0TJaV2tqHa2rtbSm1td6Wlvra239S+trHa2n9bWu
1tG/tLbW1L+0ptbS2lpHa2ptrefrtbSu/qV1tb420zbaXJtpS22jzbS5NtGG2syziTbQxtpAG2ljbehzI22qrbWxZ1Ntoa21hbbSttpaW2knbevZSttpJ22n
HbWzdtKO2lM7e3bUbtpTu2kP7aU9tYd21V6ePbS7dtXu2kU7aFfPLtpeW2p7baMttYO219baVjtpa+2knbW1dtae2kF7ai/toL20q3bQ1tpTm2lr7aDNtIO2
1GbaWFtrM22ojbWFttNW2kI7ajttod20o3bRHtpNu2h37aFdtJu20EbaQptqE22kDbS5ttH22ly7aAttru21izb3Hc21kTbRgTpUB+hAHaJDtY8O1AHaRwdo
X+2vfbW39tc+PvfWfjpI+3v208E6XAd5DtZhOlaHew7TUTpWR+kYnaRjPcfoRB2vkzwn6gQdrxN0nI7XcTpaR+p4Ha0jdKSO1iE6WofqEB2ho3W8jtVJ2l8H
6XAdoiN1hA7U8TpSB+pIHaJ9tL8O14E6XMfqQB2r43Wg9vH3GKXDdLCO0VE6TifoRB2nE3WM9tV+2luH6mgdpwN0sPbTAdpP++oAHaODdYCO0zE6QIfqOJ2h
k3W6ztApOlln6UydqrN0qk7TWTpdZ+osnaHTdZpO1ck6TSfrFJ2q03WyTtWZvj5FZ+g0naGzdIHO1vm6QOfobF2kC3WuLtK5Ok8X6XxdqIt0gc7XeTpXZ+s8
na1zdK7O19k6Vxf6+hxdoPN0gS7SJbpCl+oSXakrdIku1cW6XJd4LtZlukaXey7T1bpO1+hqXaXrPFfrWl2pqzzX6gpdqWt0na7UdbpKl+hyXaNLdI2fulqX
6Qpdq6t1qS7TxbpUV+gy3a4bdZtu1Y26XbfrNt2t+3S77tYdul336XHdp/v1uO7XQ3pcD+kxPaI7dJ8e8Xsn9bge0626XTfpCd2k2/W4ntDtekS36w49osd1
u57UE3pc1+sG3anrdadu1M26QdfrVl2vG/WMntJzekaP6Sk9qcf0jG7QPbpTD+ge3aDn9IDnYT2g5/SUHtazekbP6QbdrGd1g57Vc3pIj+oxXa9bdLOu1026
RbfqJl2vm3WLntYzelpP6Ek9oyf0oJ7Q07pF9+pB3aIHfd6ke/3dD+omPah79Zge1VN6SA97ntKjul8P6GHdr4f1kO7WA7pfd+sePaD7dLfu1126R3frLt2p
e3Sb7tRduk136W7dqDt1m57Vzf4OZ/W0XtCbekMv6HW9qRf0hp7X23pBz+t9fa5P9L6e1+d6269DOq/rBb2mN/W2XtML+lSf6wt9os/1qZ7XR/pc7+pzfaQ3
9JGe17v6Qp/rDb2rj/Sm3tUbelNf6F19qtf0iT7VF37SI32sN/WaPtIX+tjzkV7TF3pTH+ttve97r+l9vaRX9KJe1St6SS/pRX+Xy3pJr+slvalX9ZLe0pt6
6/+Vy/49l/SOPtCXekdf6hW9qnf0it7RW/pAr+otvaMv9J7e1Id6U+/pQ72nL/yMh3pLH/q9Z/4eIfWH+kzv6cX/94ekh/pSn+kVfagX9Yq+1If6VJ/pS32q
L/WBf90zfaAv9Kk+0Fv6QkPhi/7UUPilXzQUfuofDYdQ+KNhERphEBZ/NDTC+XVI5y/9qqHxTcMgNL7qH/2tofFTf+sf/a6h8Vu/6zdf+a6/9Yt+15/6Rb/p
d/2qvzUMvuo3X/+tP/xpv/Wb/tAQftEfGha/NRTCIeSkMPitYfG3vtd/9G/9R9/rB32t/+pbfa0f9IP+qyF3+U8/6C/9oF/0rX7Q9/rF94VU/tOQ93zQV/pG
3+krfaev9a2+0tf6St/rG32r7/WVftPP3vmin/W9ftZv+kk/+tt80m/6Xj/qJ/1XP+kX/Vvf6Uf9Wz/qe33vq6/1vWfIHV/rO/1b3+hHfadf9aO+0ZCXhny/
6Vd9o+/1mwYghEcABkEhABSAQREeAkWA8DAABAOBAYQHARBfZwQwBFDERCzEQDTE9IyBKHCIgoiIAIeIiIoIiIyoiIQIiI6oiIyYiI5YiIkIiISYiISoiImo
iI6YcIiAaN6PBufnRkYExEJ0REYMREBExEAsREAMREQUJEUyJEEiJPVMggSIjQSIiziIjbhIiDiIj4SIhzhIjISIj6RIjGRIijiIh6SIh4RIioRIjKSIjThI
5P1EiO3nxkccJENixEcSxEFcJEEyxEESxEUCpEB6pEMKpEV6pEA6JEcmpEByZENe5EY2JEdeZPLrkM60SIEcSI9MyIEUyIO8yIfcyIs8SI4cyIssyIscSIcc
SI4syIe8SIcs3siCdEiPfL6aA7mRx5vpkQM5kQ85kQP5kB45kQnZ/H4OZEMqZEBKpEEGpEIqpPTnp0YqpEUqpEcapEJGpEfG/1dS+zekQmZkRwFkRgFkQBpk
RgZkRkZkRxpkRGbkQ1akRy6kR1bkQlbk8zNyISNy+b38/h4h9VwogPzIhfzIipT/t0JSBuTyLIBcyI78KIA8yI/s/kUh33zIg+zIiHwohMIoiEIogsIohqIo
jmIojhIohoIoimIohIIogeIojBIojCIojoIojOIo6utFUAglUAjFUBlVUAkVUNmzEsqhJMqhNEqhJEqjPEqhLMqjDEqhIsqjLCqjIqqgMkqhDCqjDMqjMsqj
IiqjJEqhgvcroKSfWxalUAUVURaVUAqlUQlVUAqVUBrlUB91UA9/ob5nPdRCVdRCdVRDVVRHDVRDTdRGDdREXdREHdRFbdREfdT1uQZqoz6qoQbqowbq4i/v
/4WqqIa/UM1Pr4lqqIfqqIV6qIbqqIc6qIaGaIQGaIjGaIQ7aIDbuIOGaIA+6IaGaIaG6IZNmIARaI9WaIv2aI1W2IFNGIEdGIFBWI1pmIDVmIBNaIFmaIUW
aIXW6IQO6IJOaIsO6IT2aIt9GIQ+2IcdGIQlmIbV6IpO6IKFmIG5WIhpWIKFmItp6IUu6IFe6IouWIoZWIgB6IF+GIBe6IG1mIgZWItRmIi1mIGlGIZ+GIJh
GIB+2IJRWIs76IOGuIPD2Ic72Ic+aOzf0xjN0AKN0QJNMAbDMARjMASjcB2HcQfbMBljsAdbsAt7sA1bsA6TsQ2HsAsHcAh7sAvLMRnrsByzMBnHcAQncAwH
cATHcAgHsBjzMQuLMQvLcQrHcAKncAJnsBLzsRgrMQfzcQ5ncAHncApnsAFTMAcbMA5TsAFzsBIXcQ4XcAvjsAFXcQGXcRUXcQE3cRnXcRNXcRn3cBPXcQ+3
cBP3cB13cA+N0QT30ATjcA/jcAv3cBeNcA+N0Bi90QDd0BTd0AAbMRzj0Q5t0BLt0BKtsR3DsRHbMRDDsQrjMRWrsBHj0Rwt0RTN0Rot0RGd0QEd0QFt0BFt
0A570RsDsRcDsR1LsApT0RWd0RELMBfTsQBLMBULMBVz0RPd0Rk90RldsRQLMB390Rfd0R/d0RNrMB0TsQYTMRJrsBTTMRSD0RdD0Rf9sRlrMBK30QC9cRt7
cRi30Rt70QhN0QCN0BxN0QhN0ByjMRhDMRojMRjXcBuHsRWjMQm7sRObsRubsRXrsBWTcBD7sRMHsRO7sQzrMAnLMAkzcRTHcQRHcQT7cRT7cRCLMBPzsAjL
MBMncRxHcRKncRwrsAjzsALzMBtncR6ncRancRLrMRtTsB5TMBbrsQKzcRHncRa3sB5jcQWXcB5XcB4XcQPXcAk3cAlXcBfXcAN3cQO3cBe3cQ130QSNcBdj
0QR3cQtjcQe3cRd3cBf3MAPTMRcTMR0zMAojMRFDMBgjMQQjMQr90BeD0Q+DMQQ90B190QOd0R090Bf90AUd0Bld0Bk90BZt0AGt0BJt0Apt0BbN0BQt0Qwt
0cr/XpqhD3qjGwahN/pgEAaiN0ZgIAZhBIZjICZgPIZjAoZjBKZhKsZjGsZjAuZiKqbhOq7hMC7jEq7hMq7hOi7gPC7hAi7hMs7gNM7jDM7jAk7gOE7jBI7g
OE7gNM7gAPbjCHZhJ/ZjF/bjALZgM3ZiC3ZiF9ZiDTZjLTZjC5ZiDdZiIRZgKZZgARZiNVZhCTZhFVZjEzZiFXZgIzZhB7ZjI/ZhO3ZgH/ZiOw5jL/ZhDuZh
PuZgNuZhCmZjDsZhLKagCcZiHFqgOZqgNZqjBdqjnf/L1g7t0Qkd0Q5d0RGd0As90RUD0BO9MAD90RPD0B8DMAxD0R9jMBTDMAajMRSTMQmjMRmjMQazMBOT
MAuTMBnzMQ8zMR8zMQsbsB63sBLrsQErsQLrsRKLsAKLsQgrsRyLsBjLsQyLsA7LsBzb/C97D7ZiG/ZgN7biEHZjDw7hIHbjGA7iEI7hKA7iFI7iGE7hJI7i
HE7iFM7hLE7iIs7iHK7iCi7iJm7gCm7iCq7iFm7gJu7jNR7jNcbgMUbhDR7jDe7jMe7jLZ7gLbbhCcbgHZ7gHe7jCR7gbzzF39iCp9iG93iK93iAp3iAf/AM
/2AUnmEL/sUz/IsHeIaH+IDn+IDReI6t+A/P8R8e4jke4iNe4CNG4gVG4xNe4BMe4gUe4TNe4jM24yVG4gte4gse4SUe4Ste4Su24hU24xte4Rse4RXCWWBs
YSycsYUytu8IZWGMTYwtsN8IZd9BJhbYT/zGd4S3cBbGwlp4C2OhLZT9xh+Ett/4gV/4iR/4ie+A/cIPOPsFWAT7jZ+IYD9hFtlC2x9Etj+IaFEsjIWyKBbK
Ill0C29hLbqFtagWwwILZzEsnEWz2CZGFtvIYlo0i2UxLIrFsmgWydRiWSSLZVEstsWwWBbB1CJZTIthsc1MLYJFtygWzaJaFItukS2CRbKIFsEiG8zMGUzN
7CfimFkcc74W134hrv3EL0S0eBbB4tlvhNw+vv1BfItofxDKElgkS2CRLZJFtoQW2hJayL/vi2qJLIolsjD+VYktrCW2qBbWwlkSi2ZJLLpFs+iW1MJbUgtn
4S2mJbMYlswC/9rkRpbcYhoZWyr7DrXUFsvY0lkKS2diKSyWpbcUlt7YUlhsy2ApLYPFspQmltFSWkaLbSlNLZOlskz2HamMLbOltswWy1Lbd2SxNJbF1NLY
D2S1NJbVviONwbJZWstmP5DW1LJbWstusLSW03JZDstpuS2X5bU8ls/yWj7Lb3ksp+WwvJbT13JZbstv+Sy35bMclsvyWR7LYfktt+W0/JbT8lpBK2QFrKAV
tkJW1IpYMStqxay4FbGCVsCKWkFfK2SFrbgVs8JWzApYIStmRayAFbfCVtCKW0EraiWtlJWwklbaSllZK2PlrKyVs/JW1kpYGStrJa2ElbdyVsrKWykrbeWs
hJWyclbG10tbSStvJa2sVbRKVsEqWmWrZFWtilWzqlbNqltVq2BVrKpVtApW3apZJatulayyVbMKVsmqWRVfr2wVrbpVtKrW1jpYG2tpbT3bWAtrZC2siTWy
ltbC6lkTa2j1rJE1sbrW0OpYXatnDa2W1bU6VsvqWA2rabWshv1lNT1rWG1rYH951rb61tgaeNa3ptbcGns2tWbW3JpZK2ttza2VtbdW1s7aW2trZW2tnXWw
ttbe2lktq2l/WWtrbM2tntW1WtbI/rIG1shq2V/WyOpZLWtpDayxtbTW1t5aWntray2tkTWwltbYz2tq9a2VNbOm1sRqWw1rYvWttjWxGlbHmlgda2htrJ21
sjbWwdpZG6tvTayNtbL61saaWAvrY/1tgPWxAdbLOlkf62VdrJd1tC7WyXpZd+to3ay7dbGO1t+62QDrb92tm/W1Ltbd+lgX62p9rJN1sf7Wz/paf+tr3a2/
dbV+1t/6WFfrYd2so/WwjtbZOltH62W9rKd1tgHWw3rbAOtmPWyA9baeNsB6Wi/rar2tn3W1ntbbulhn62ldrKd1tb7WwzpbX+tsXayf9bYe1s96WF8bY+Nt
go2xCTbKBtkYG2VDbJQNtCE2yEbZcBtow2y4DbGBNt6G2QQbb8NtmI21ITbcxtgQG2pjbJANsfE2zsbaeBtrw228DbVxNt7G2FAbYcNsoI2wgTbYBttAG2Wj
bKQNtgk2wkbbBBtmI2yCjbaRNsFG2igbaqNtnA21kTbahthgG2lDbKQNtbE2wgbbWBtsQ2ycjbYRNs5G2FibY/Ntgc2xBTbLJtkcm2VTbJZNtCk2yWbZdJto
02y6TbGJNt+m2QKbb9Ntms21KTbd5tgUm2pzbJJNsfk2z+bafJtr022+TbV5Nt/m2FSbYdNsos2wiTbZJttEm2WzbKZNtgU2w2bbAptmM2yBzbaZtsBm2iyb
arNtnk21mTbbpthkm2lTbKZNtbk2wybbXJtsU2yezbYZNs9m2FxbY+ttg62xDbbKFtkaW2VLbJUttCW2yFbZcltoy2y5LbGFtt6W2QZbb8ttma21Jbbc1tgS
W2prbJEtsfW2ztbaeltry229LbV1tt7W2FJbYctsoa2whbbYFttCW2WrbKUttg22wlbbBltmK2yDrbaVtsFW2ipbaqttnS21lbbalthiW2lLbKUttbW2whbb
WltsS2ydrbYVts5W2Fo7b2fsnJ2y83bOjtg5O2xH7JSdsy122DbbFjtih22TbbaNtsm22GY7ZBvtoB2yTbbRztpBO2Nn7ZAdtPN21s7YSdtkh+yk7bFNtt22
eG6yPbbXtth2O2JbbK+dtZN2yM7bcTtp5+2knbVTtteO2yk7YnvtvJ2y47bZDtpGO2eb7bCds4O22c7ZGTtoB+yEHbf9dtz22n474PNe225bbb9tt9223fbY
btvq8x47acdst520E3bM86QdtxN22vbZMTvhuc922m47Zjttq+20bbbVdttO22FbbZvtsh22zQ7YNjtqB2yXbbP9tssO2AE7aqfthB2w07bLttoO229bbZcd
tW22047aTttnR22fnbZ39tre2kt7Z2/tsb21R/bYXtpbu2yP7JJdtsf2yC7aJbtgF+2yXbKHdsEe2EO7aBfsjT2w1/bGHtoDe2dv7LW9sIv20F7Ybbto1+yy
50W7bXfssl2zx3bZ7tgbe2EP7Z09sxf2zl7YG3tpd+yZvbTHdsfe2Ut7ZpfsgV2wt3bJHtlbe2CX7K29tgd2357bM7tnz+yO3bP7Pt+xa3bF7tk1u2XX7Lbd
sis+37YX9tRu2Qt7bk89X9gze26v7K49teeed+2G3bKndsOu2A27alfslt2w63bFrtpNu25X7b5dtSd2327aVbtnN+2+3bcn9sqe2317ZTftil23e3bFbtoT
u2o37IndsLv2xO7aKzMnDi5w5uBCO7hQLrQLHNy/Fsr9Y/9aaBfKvbd/7G97b//aP/bH/rbf9sfe29+m7reJU/fHfps5deLYvbc/xu6bvbeP9q/ne/tmod1H
+26h3b/20dSx+2Pmwjl25tipC9x3C+cCF9p9N3OBC+f+sd/2t8H9Y6Ec3G/7x+DE/bbwjl0498vCu3Dup4Vz3+2n/bKQ/N0+2gf7aR/tq320b/bVPvj8zdiF
dV+NXXgX1oWQ3A8L68J7/rDP9tXCus/2wT7bf/bBvtpn+2Qf7D/7Yp/sP/tl/1kY98u+2H/2077YL/tlYRy58O6XkftiH+yT/bQP9sXCuP/ss4Vxn+2HhXE/
jFxal8qlccldWpfGJXJpXEKXyCV3aVwkl9BFdJFcIpfQRXARnXMRXCQX0SVwzsV3CVwE51xqF9+lcqldAhffpXWpXSqX0kVwCVxKF8tFcFFdJM8ILpZL5KK6
2C6Ri+SiutQupUvg0rqkLqVL61K61C65i+2SuuQukYvt0rrkLqmL6OI759K4iC6hS+Piu4gujUvl4rtkLqVL6uK5ZC6pi+uSutgurovnc2wX1UV2cV1UF9NF
dbFcTBfZ51gupUviYrqULplL4pnCxXFJXDLPOC66i+mSuOgusovuorjILqaL7qK5yC6Ki+GiuSgunoviErt4LoaL4uK6GC6ei+cSuxQumYvnUrgYLrKL5uK6
yC6GS+yiuOgusYvu4rjELo5L4TK79C6Ly+xyuZwus8vicrl0Lr3L7LK57C6Dy+myu2wuncvgsvtaJpfZ5XTZXGaXyaVzuVxWl8Old1ldRpfFZXS5XHqfcroc
LrvL6XL5b3qXzmV3WV16l93lcFldOpfRM6vL4DK5jC6dy+ZyuYwum8voMrkMLqvL5TK4XC6bK+DyuIKugCvuirkCrqAr7nK7PK6AK+yKuLyumCviCrvcLq8r
4mv5XQFXzBV2BVx+l9sVd4VcUZfHFXL5XEGXzxV3eXwq5oq6Iq6YK+6/eVxuV8QVcnlcEVfUFXK5XT7PQi6vy+/yudyusCvu8rnCLp/L7/K6Qq64y+uKu8Ku
rCvpyrmyrpyr4kq4kq6sq+gqudKuiqvkKroSrrSr5GtlXFlXxVV0ZV0ZV8KVdxVcZVfOlXeVXUlXwZVyJV0pV96VdOX9pMqukqviyvlvSVfCVXIVXElXyVV2
FVwJV8qzgivtyrjyrpQr40q5Eq6iK+/KuNKugivvSrvyrqKr5aq52q6Wa+Dqu1qutmvgqrpqrpar7+q6Oq6qq+7q+lUdV8vVcdVdLVfd/Y9jegy3o1miABy7
Vim2bdu2bZ6c2LZtndi2bfuLbdtO7nP3n3dqVtd09/TeU43qUi1qQI2oLjWg6lSXalJ1qkV1qQ7VpEZUnWpSHWpIDag+NaRG1IBqUXWqRvWpVsD/39egmlSX
alDdwDo1qQbVo0ZUk+pTXWpE9akR1aNW1IRaUCtqRk2oOTWmptScmlJLakGNqTm1oCbUmFpRc2pJragFNadm1JKaUjNqRS2pCTWlxtSEmlFT6kCtqR11oDbU
mtpSEAVTWwqm9tSOgqgttaPWFEQdqC21pw7UjtpSG2pPwdSGOlB7ak3BFEStqQ0F0wAaTINoAA2i/tSH+lNv6kMDqD/1pN7UnXpSH+pNPagndade1JG6Uz/q
Tn2pH/Wi7jSQ+tIgGkj9qC8NpoE0iLpTN+pB3akrdaPu1IW6UnfqRJ2pO3WkTtSdOlMXmkDTA3ahzjSKOlMnGkUTqDMNpU7UkYbSKOpEw6gj9aJhNJQ60mjq
Rf1oNA2jXjSR+tFAmkijqR9No4E0mKbRYBpA02giDaQZNID60AyaRgNoFvWhnjSLZlAfmk09qQfNplnUk0KoB3WjEJpNPWgmdaOuNJNCqBtNp67UhabTTOpK
g6gvdafe1J8GUe/AW82lqTSN5tI0WkhLaCEtpyU0lxbSSlpOq2klLaHltIpW0mpaSqtpBS2lVbSa5tMKWkTzaRFNp/m0lFbQZJpOE2gyzafpNJYm0CgaS5Np
Ag2nUTSUhtNYGkVDaCgNoyE0nIbSSBpGo2kkDaFhNJ5G00QaTyNpNE2iiTSNJtF4mkhTaRJNo+m0iGbSHFpOC2kOTaMZNIcW0jSaQ7NoOc2hGTSL5tFqWk7z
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
axvobmutrJ61s1bW1npaN+tlPa2rdbPe1sd6WG/rYd2tt/WyPtbbelov6249rJt1t27W1bpab+tuXa2n9bZu1sP6WDfrY72sn/W3vtbPBlh/G2yjra9Nsb42
2obYYOtrY2yI9bUJNsb62jE7YDvtmO20tXbMpth8O2bzbY0dszW2w47ZDjtgxwLPD7Wx1t+m21SbYNNtgo21ORZiU22OTbXpNsyGWn9bZAssxBZZiM2xlbbc
FthKW2CLbJwNs/623tbacltvy22lzbRx1t+W2EzrbyfsoO22E7bbNtoJ22hL7IStt612wrbaPjth++ygnbAl1t+22247aNvtoO23TbbRdtsm223bbbVttE22
1JbYRltqG221zbMlttQm20xbYpNtic2zUTbOZtoom2mTbZCNs1E2yIbZOBtpw2yQjbShNswm2VAbaZNsrA21GTbWJtkMm25jbYbNsek21+bYDFtsc2yuLbZF
NscW20pbZKtspS22DbbSVtkGW28rbYNttfW2zbbaBttl+2yr7bKtts3220HbZ/ttn+2yLbbTDtgWO2B7bZ2ttZ22znbaFlthy22trbC1ts4W2gJbbgttua2w
2RZiC2y2LbCFNs2mWohNsxCbbRNtgk21iTbVptkIG2MTbIRNsIk20MbYCBtoQ2yMDbchNtCG22AbYuNtsA238TbaBtssG23jbZZNsdG2zKbYLFtm822Kbbb5
tsw22xqbb3tsh62xPbbGNtteO2A7bK/tsD120o7aYTtph+24HbH+NsBOWH87YiftiB21k3bCjthw6xeYf7z1s4HWz4bbiEA10frZCDtkW2yvHbJlNssO2WZb
Zodsj222Q7bX9tghm2X9bKQNCPwKE22azbBJNtHm2jSbbXNthk2zQTbARtpim2uzbbHNtoW2yhbaCltli22hjbIBNsg22ApbZxtsla2wbbbOttg222DrbJtt
sUM22QbYKJtnA2yyHbHttt+O2CbbbkdstW2yI7bUVtsRm2dL7Yjtsm12xPbbLjtiA2yeHbJ+gS/okPW143bYDtlxOxT4Wk7ZBDtl/W2CTbDTNtZOW38ba+vt
jK21M3bM1toJO2vr7awds/U2wP6zifaf9bOJNsAu2SS7ZBNtkh2yy7bNLtsR22bn7I5dsTt2zK7YCbtrV+yunbMrdszu2VW7Z+fsqh23+3bV7tsxu2rn7YFd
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
0gOd1X96oVeS80KP9Eov9ECPBOeF5MRwYjl+TgxHTiwnhgNHjo8Tw/Fz/B0/J67j7/g4fs5vfuZ9estTn+mtOPKUtz7zN9/zPq/zPX/zPkOUX3EUojjy1nNe
52U+53teZ3F1VH4VV36F6DYv8wJv8zkvc4g6qrgWqKOG6BYv8BJv8TYvcIUWaIjOaYFW6Blv8RKf8RKv8aLOaYXe8Rmv8R7f8Rof6pwu6q4e6qJ+8R3v8RN/
8R5f6qHu6qle6q6i6xc/Maqi6xPpvNRTvRWdp/JTdEWVn9IoumI6dN7qp2I6b5VPxZRG+ZRGfvJ1Yjo/5eX4Oj/l7/g6Xk4HDVYxdVAx5dN8LddgzddgdZCP
4+X8kI/j73g5MZwfeqMYjo/zQ2d1Qct1Vss1X3De6IngxHDe6IHu6IIe6ILO6oWe6I5e6I4e6IXgPBH1kF8ZU18ZTTEVTXEVU9RXfuRNPuRHPiSVTnFVUOkU
U3H1kld5ky95kx9ZUgUVoZJKp4K6y4u8yru8ypccppKK0CINU4Tu8Aov8g4v8i5XaZgW6bxWaZFe8Arv8AVv8Aova5XO6wNv8AUf8AY/8LEu67zu67IeC3rA
D/zCB4Re674e67nu67Vi6AshL31hDDnOc73Wez2X4/jLSzHkrxhKq9jOeznOb71XbKeA0qqECshfaRXH+a3YjrfzW3GcuI63E8fppBIaqk4qoBJaqKFaqYXq
pKHyc37J2/FzvJ24TiznnX4plvNLfs5/WqlL+k8LtVJynumd5LxTLOeRLumeHuk/XdIr3dMzvdIj3dMrPZMcT8fbie54Or/l7Xg40Rwv57t+y9P5rN/6rs96
r9/6qa/ycH7Kw/FyPuqrfuq5Puujnuu9PuutPuqnnuq5PuqpPuqtbuu+nuu2nuupbuq2nuq6Luu+ruu+buuubuqpruqm7mqdVumy1umyruuiruqu1uiqLmqS
hmmVJmmV1mmF1uiiJmiNVqiJhmmSSmqYmmiIJmiFwjRBQxSmkmqi4grTEBVXSYXJVzGVTiFKp5IKUUkVV4h8lU6x5asQeYiKKQ/FlK+8FVshchRb3vpJykM/
+ZHUbzry1nc6+s23/MiffMmPfMv3/M7ffM3vfM+nfMm3vMuXfMrHvMunfM7HfM3nfM33vM27fMzbfMznfMIXvMNbvMO7vMW7vM1HfMI7fGR33/AFn/ADX/AN
n/ERb/EVH/EZf/AD3xD6wB98x1d8xnf8xleMIugHYwiKol/8xnf8RekbfRRDUZRWMeSjWEorH0WX9IvRFUtSGqVVLKVRLEXXUJVQYxVTCaVVMaVVGhVTY5VQ
I7s7UUPVWCs1VBM1WOPVSIPVSMW0Vis1UZe0Umu1XKs1Xss1XoN1TZe0Vvd0Sdd0S/d0TRe0Wst1QVe0Ws90T7f0TLd0Q3d0RRd0Rzd0RU/0TDf0xO5+0js9
0y+90yd90Cc90wc90xN90y990ht90BNFdX7pm7ydX4rq/NAHvdEPfdEH/VAU54uiO95OVMfLieL8kJcTzYnifNQOHdBXHdAxfdVHHZCHc0yn5OF81TFFczyc
U4rinNJRRXGiOaf0RUe1X18UxTmqD9qv7fqgL9qvj9qlHfqoz9qlzzqkXfquEzqk7zqkz/J0TuuEPJ0T+q7ozml5OlGd4zqtqM5pRXe+6aCO65uOK6rzSTt1
UJ90UN+0036f27VTH3RLc7VR1zRVc3VNc3VLazVV1zRRPTVVEzVVa9VYDdRTjdVTE1VPjdVI9dRAjXVLG7VeN3TL5nrN1hXN1mRd0Q3N1mpd0WSN12R113it
1mQ1UnfVUyONV3f5KIeKKIoyKoeiKId89IMZFUVvmFwZ9YYZ9YNPmFDJ9YTJ9YYJ9YSPGF8J9YixVESFFEs+KqJYKqRskrIpvaRYyqZvlNLrFdMrUK/4jen1
iIGKr0d8xUA9ZQol0ltmUgq9ZQo95U9m0lt6KKcyyUOZ9JO+Kqqc8lVOeaiwfBVbhVVUvnrMREqgx3zKRHrMBArSawYpg17zMYP0na+ZQY4yKLscfWcGxVZ2
FVZsOcquJuqlhpqkaeqlSeqlJlqnaZqk65qnabquaVqn29qkebqtebquDbqtm9qgTbqtMNVXD01QD03RBIWph9ZogqboqqZojq5qjabopuZog27qquYoTA1V
X2FqooY6odM6oxM6o391SCf0r/bpkP7VMZ3UKe3SIe3TPzqmA/pHJ3VM27RL+7RJO7RLm7RL27RHB7RDe/SPDmiZNmmbNmiH/Zdu0jJt0R7t0Bbt0AbN0jwt
0zTN0ywt0QbN0RJt0QYN0jTNUi9N0yDN0BxN0Qwt0Ry1Vi8NUkP1UmsN0BT10ADN0BSVVUO1VlHVV0MVVUOVVUv1UH211AD1UF4VVVkVVn37UyqqvCqtlqqv
0qqvwsqqnMqr3CqtwsqtwsquTMqprApWJmVVFmVXBmVRbmVXCmVSsFIoWMmUSlmUQamUQUFKpBRKpkRKpnhKolQKUhIFKYESKpHiKaHiKakSKoESKb7dDVAS
JVCAEii+kiupUiu5EiqpEitA8ZVY8RWojEqu1Mqo1ApVSiVWoNIrpQKVQ6HKoxzKqFBlVkqlVzZlVnoVUR6VURHlUB7lUmZlUyHlUjY1UBm1UgMVURk1UCEV
USnlUiHVUyE1UD2VUiH1VCsNVE81UCu1UCnVU3e1UD1N1UDN1FT11ED1Vwt112T1V3fN1Uwt1VxN1UxNV39N1mxN12Rt1FJt1UbN1VIt1nTN1not1mzt1Fbt
1U6t10bt1EZt1WYt1nod1E7t1UHt1RFt12at13at104d10Ed0W5t1nad0XEd0X7t1nad1nGd0WHt1n4d1n4d1UkdtnlUp1RbuZVF1ZVFqVRdtZVFzVRaudVM
uVVblZVKSVRZ1ZVKbdVSpdVWpdVM5ZVEASqvykqiLhqgluqilmqrcgpQYpVTeQWoj2ZogPpogLqokhIrpSqpnBJrhJZohkZohvqomlIqs6qpklJqjJZohGqp
mjJri5ZojHKpljIrl5qqlvZoi8aolJoql0qpjZrqH+3RGLVQG5VSC3VWG53UPxqjkxqj0eqv3uqs/uqsFjqskxqt6eqt/pqu4eqt3Tqs0Vqs4ZquxRqt4dqs
3RqtzXa3rrIqr2oqWFlVU1lVV82VV2XVXHWVV1WVTMGqqmDVVHuVVWu1V3OVVUXFUzJVVDJVVTe11iB1U3u1VgUlVTxVUDxVVD8N0iz1UzcNUhWlVlJVUVJV
0CjN0jKNUj/NUg2FKrVqKLWqaJxGaZnqKFQ1tE3jtEx5FKo6yqM6Ctc+jdM2lVEehauMwtVO/2qc9qmVyqidWqmduuqMxulfndFYjdNAdVVfDVQrddURjdUZ
zdRA9dVM9dVI7dVYHdFSzdRILdVIjdVWjdVebdVS++nRGqNxGqvRGqFxGqMRGqVx6qN+GqU+6qZ+6qNRGqEu6qY+aqv26qa26qYuaqbmaq9m9v+xmdqrrWqr
rpqpumqqrqqrrv1Nq6qaqqyKqqrKqqnqKq+KqqxyqqCKKqeKKq9KqqIKqqQKKqdqqqEqqqY6qqFqqqJKqqU6qqamqqNaaqpw1VEbhaup2qidwtVZ7dRGndVV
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
"""


def _pilih_backend():
    import matplotlib
    if matplotlib.get_backend().lower() in ("agg", "pdf", "svg", "ps", "cairo"):
        for b in ("TkAgg", "QtAgg", "Qt5Agg", "WXAgg"):
            try:
                plt.switch_backend(b)
                return
            except Exception:  # noqa
                continue


if __name__ == "__main__":
    _pilih_backend()
    figure = build_app()
    plt.show()