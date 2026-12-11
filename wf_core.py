"""wf_core.py  -  INTI SIMULASI wallflower (tanpa GUI, hanya numpy)

Dipakai oleh  : wallfollower_sim_rev12.py  (tampilan 3D)  dan oleh MATLAB (lewat  py.wf_core.api_json(...) ).
Isi           : fisika robot (motor orde-1, differential drive, HC-SR04 3 buah), logika firmware ESP32
                (EMA 0,5 -> PID -> PWM dead-zone -> L298N), profil setpoint yang berubah terhadap waktu,
                Ziegler-Nichols, IDENTIFIKASI SISTEM (motor & dinamika lateral), tuning PID dari model hasil
                identifikasi, ekspor data (CSV/JSON/MAT) dan jembatan ke MATLAB.

Uji cepat     : python wf_core.py            (jalankan pengujian mandiri, cetak hasil identifikasi)
"""
import json
import math
import os
import sys
import time
from collections import deque

import numpy as np

# ---------------------------------------------------------------------------
# GEOMETRI ROBOT  (model CAD WallFollower_Assembly_rev13.step), satuan meter
# kerangka robot: x depan, y kiri, titik asal = tengah as roda
# ---------------------------------------------------------------------------
R_WHEEL = 0.0325                     # jari-jari roda (diameter 65 mm)
TRACK = 0.1613                       # jarak antar pusat roda menurut CAD (+-80,65 mm).  Laporan memakai L = 0,183 m:
                                     # isi P["track"] = 0.183 bila ingin dinamika sama dengan model laporan.
WHEEL_Y = TRACK / 2                  # posisi lateral pusat roda (untuk gambar, tetap mengikuti CAD)
CASTER_X, R_CASTER = 0.0937, 0.010   # pivot roda caster di depan as roda; jari-jari roda caster
ANG_SIDE_CAD = math.radians(59.4)    # arah sinar sensor samping terhadap sumbu depan (dari CAD)
SENS_POS = {"left": (0.1042, 0.0850), "front": (0.1442, 0.0), "right": (0.1042, -0.0850)}
SENS_Z = 0.060                       # tinggi transduser HC-SR04 dari lantai
SIDE_Y = 0.0850                      # |y| sensor samping (dipakai untuk pose awal)
# kontur tabrakan = persegi panjang ukuran terukur robot (termasuk roda): panjang 21,5 cm x lebar 18,5 cm.
# Belakang tetap di x=-0,0488 (CAD), jadi depan di x=+0,1662.
FOOT = np.array([(-0.0488, -0.0925), (-0.0488, 0.0925), (0.1662, 0.0925), (0.1662, -0.0925)])

T_WALL, H_WALL = 0.02, 0.15
S_RMIN, S_RTIMEOUT = 0.02, 2.5       # HC-SR04, timeout 15 ms setara 2,5 m (seperti pulseIn pada firmware)
TS, DT = 0.06, 0.01                  # periode kontrol firmware 60 ms; langkah fisika 10 ms
NSUB = int(round(TS / DT))
STRAIGHT_LEN = 60.0                  # panjang lintasan lurus [m] (cukup untuk uji identifikasi 90 s)

# --- profil daya ---
POWER = {
    "A: 7,4 V (LM2596 -> L298N)": dict(vmot=5.4, max_duty=0.90, dead=0.25),
    "B: 4S langsung (14,8 V)": dict(vmot=12.8, max_duty=0.38, dead=0.10),
    "C: 3S langsung (11,1 V)": dict(vmot=9.1, max_duty=0.59, dead=0.15),   # baterai Tattu 3S pada CAD rev13
}
K6 = 20.9                            # rad/s per duty pada 6 V (TT motor 1:48, ~200 rpm)
POWER_A = list(POWER.keys())[0]


def duty_of(u, power):
    """pemetaan perintah u (-1..1) -> duty PWM, persis seperti fungsi duty() pada firmware."""
    pw = POWER[power]
    u = max(-1.0, min(1.0, u))
    if abs(u) < 0.02:
        return 0.0
    return math.copysign(pw["dead"] + (pw["max_duty"] - pw["dead"]) * abs(u), u)


def v0_of_base(base, power=POWER_A):
    """kecepatan maju lurus [m/s] untuk perintah dasar 'base' (kedua roda sama, tanpa bias)."""
    return R_WHEEL * K6 * duty_of(base, power) * POWER[power]["vmot"] / 6.0


def base_for_v0(v0, power=POWER_A):
    """kebalikan v0_of_base: perintah dasar yang menghasilkan kecepatan jelajah v0 [m/s]."""
    pw = POWER[power]
    duty = v0 / (R_WHEEL * K6 * pw["vmot"] / 6.0)
    return float(min(1.0, max(0.0, (duty - pw["dead"]) / (pw["max_duty"] - pw["dead"]))))


# ---------------------------------------------------------------------------
# DUNIA (dinding)
# ---------------------------------------------------------------------------
def _arena():
    A = 1.5
    W = [(0, A, 2 * A + T_WALL, True), (0, -A, 2 * A + T_WALL, True),
         (-A, 0, 2 * A + T_WALL, False), (A, 0, 2 * A + T_WALL, False),
         (-0.9, 0.3, 1.2, True), (0.3, 0.9, 1.2, False),
         (0.9, -0.3, 1.2, True), (-0.3, -0.9, 1.2, False)]
    return np.array([[x - l / 2, y, x + l / 2, y] if h else [x, y - l / 2, x, y + l / 2]
                     for x, y, l, h in W], float), W


def _straight(length=STRAIGHT_LEN):
    W = [(0, 0.8, length, True), (0, -0.8, length, True)]
    return np.array([[x - l / 2, y, x + l / 2, y] for x, y, l, h in W], float), W


class World:
    def __init__(self, kind="labirin", length=STRAIGHT_LEN):
        self.kind = kind
        self.length = length
        self.SEG, self.WALLS = _arena() if kind == "labirin" else _straight(length)
        self.n = len(self.SEG)
        # konstanta segmen dihitung sekali (dipakai ribuan kali per detik oleh ray() dan clearance())
        x1, y1, x2, y2 = self.SEG.T
        self._x1, self._y1 = x1.copy(), y1.copy()
        self._ex, self._ey = x2 - x1, y2 - y1
        self._L = np.hypot(self._ex, self._ey)
        self._inv2 = 1.0 / (self._ex * self._ex + self._ey * self._ey)

    def ray(self, px, py, a, mx=S_RTIMEOUT):
        dx, dy = math.cos(a), math.sin(a)
        x1, y1, ex, ey = self._x1, self._y1, self._ex, self._ey
        den = dx * ey - dy * ex
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((x1 - px) * ey - (y1 - py) * ex) / den
            u = ((x1 - px) * dy - (y1 - py) * dx) / den
            sphi = np.abs(den) / self._L                     # |sin| sudut antara sinar & dinding
            tf = t - (T_WALL / 2) / np.maximum(sphi, 1e-3)
        ok = (np.abs(den) > 1e-12) & (t >= 0) & (u >= 0) & (u <= 1)
        d = np.where(ok, tf, np.inf)
        d = float(np.min(d)) if np.isfinite(d).any() else mx
        return max(S_RMIN, min(mx, d))

    def clearance(self, x, y, th, pts):
        c, s = math.cos(th), math.sin(th)
        if pts is FP:
            # jalur cepat: bila lingkaran pembungkus kontur robot masih jauh dari semua dinding, kontur pasti tidak
            # menyentuh dinding -> kembalikan batas bawah (> 0) tanpa menghitung 28 titik kontur.  Nilai pasti hanya
            # dibutuhkan saat dekat/menyentuh dinding (deteksi tabrakan), dan itu tetap dihitung persis di bawah.
            cx, cy = x + _FOOT_CX * c, y + _FOOT_CX * s
            x1, y1, ex, ey = self._x1, self._y1, self._ex, self._ey
            t = np.clip(((cx - x1) * ex + (cy - y1) * ey) * self._inv2, 0.0, 1.0)
            lb = float(np.hypot(cx - x1 - t * ex, cy - y1 - t * ey).min()) - T_WALL / 2 - _FOOT_R
            if lb > 0.005:
                return lb
        px = x + pts[:, 0] * c - pts[:, 1] * s
        py = y + pts[:, 0] * s + pts[:, 1] * c
        x1, y1 = self._x1, self._y1
        ex, ey = self._ex[None], self._ey[None]
        t = np.clip(((px[:, None] - x1) * ex + (py[:, None] - y1) * ey) / (ex * ex + ey * ey), 0, 1)
        d = np.hypot(px[:, None] - x1 - t * ex, py[:, None] - y1 - t * ey)
        return float(d.min()) - T_WALL / 2


def _foot_points(n=7):
    pts = []
    for i in range(len(FOOT)):
        a, b = FOOT[i], FOOT[(i + 1) % len(FOOT)]
        for k in range(n):
            pts.append(a + (b - a) * k / n)
    return np.array(pts)


FP = _foot_points()
_FOOT_CX = float(FOOT[:, 0].mean())                                   # pusat kontur robot (sumbu x robot)
_FOOT_R = float(np.hypot(FOOT[:, 0] - _FOOT_CX, FOOT[:, 1]).max()) + 1e-6   # radius lingkaran pembungkus

# ---------------------------------------------------------------------------
# PROFIL SETPOINT  (setpoint tidak harus garis lurus)
# ---------------------------------------------------------------------------
PROFILE_KINDS = ["Konstan", "Step", "Kotak", "Tangga", "Segitiga", "Sinus", "Chirp", "PRBS", "Kustom"]
PROFILE_HELP = {
    "Konstan": "setpoint tetap = nilai slider",
    "Step": "loncat +Amp pada t = t0",
    "Kotak": "gelombang kotak  +-Amp, periode T",
    "Tangga": "anak tangga 0,+1,+2,+1,0,-1,-2,-1 x Amp/2, tiap T detik",
    "Segitiga": "gelombang segitiga +-Amp, periode T",
    "Sinus": "sinus +-Amp, periode T",
    "Chirp": "sinus +-Amp, frekuensi naik 0,03 -> 0,5 Hz selama T detik",
    "PRBS": "acak biner +-Amp, lebar bit T detik (untuk identifikasi)",
    "Kustom": "dari berkas CSV (kolom: waktu[s], setpoint[cm])",
}
DEFAULT_PROF = dict(kind="Konstan", amp=4.0, period=16.0, t0=3.0, f0=0.03, f1=0.5, seed=3, custom=None)
SP_MIN, SP_MAX = 6.0, 38.0            # batas setpoint [cm] (jarak sensor tegak lurus, dipotong 40 cm oleh firmware)
_PRBS_CACHE = {}


def _prbs(seed, n=1024):
    k = (int(seed), n)
    if k not in _PRBS_CACHE:
        _PRBS_CACHE[k] = np.random.default_rng(int(seed)).choice([-1.0, 1.0], size=n)
    return _PRBS_CACHE[k]


def _tri(x):
    return (2.0 / math.pi) * np.arcsin(np.sin(2 * math.pi * x))


def setpoint_series(prof, base, t):
    """setpoint [cm] pada waktu t (skalar atau larik) untuk profil 'prof' dan nilai dasar 'base' [cm]."""
    prof = prof or DEFAULT_PROF
    t = np.atleast_1d(np.asarray(t, float))
    kind = prof.get("kind", "Konstan")
    A = float(prof.get("amp", 4.0))
    Tp = max(float(prof.get("period", 16.0)), 1e-3)
    tau = t - float(prof.get("t0", 3.0))
    on = tau >= 0
    y = np.zeros_like(t)
    if kind == "Step":
        y = np.where(on, A, 0.0)
    elif kind == "Kotak":
        y = np.where(on, A * np.where(np.sin(2 * math.pi * tau / Tp) >= 0, 1.0, -1.0), 0.0)
    elif kind == "Tangga":
        lev = np.array([0, 1, 2, 1, 0, -1, -2, -1], float) * A / 2.0
        y = np.where(on, lev[np.floor(np.maximum(tau, 0) / Tp).astype(int) % 8], 0.0)
    elif kind == "Segitiga":
        y = np.where(on, A * _tri(np.maximum(tau, 0) / Tp), 0.0)
    elif kind == "Sinus":
        y = np.where(on, A * np.sin(2 * math.pi * np.maximum(tau, 0) / Tp), 0.0)
    elif kind == "Chirp":
        f0, f1 = float(prof.get("f0", 0.03)), float(prof.get("f1", 0.5))
        tt = np.maximum(tau, 0)
        ph = np.where(tt <= Tp, f0 * tt + (f1 - f0) * tt ** 2 / (2 * Tp),
                      f0 * Tp + (f1 - f0) * Tp / 2 + f1 * (tt - Tp))
        y = np.where(on, A * np.sin(2 * math.pi * ph), 0.0)
    elif kind == "PRBS":
        s = _prbs(prof.get("seed", 3))
        idx = np.clip(np.floor(np.maximum(tau, 0) / Tp).astype(int), 0, len(s) - 1)
        y = np.where(on, A * s[idx], 0.0)
    elif kind == "Kustom" and prof.get("custom") is not None:
        ct, cy = prof["custom"]
        return np.clip(np.interp(t, ct, cy), SP_MIN, SP_MAX)
    return np.clip(float(base) + y, SP_MIN, SP_MAX)


def setpoint_at(prof, base, t):
    return float(setpoint_series(prof, base, t)[0])


def load_profile_csv(path):
    """baca CSV 'waktu, setpoint_cm' (pemisah koma/titik-koma/tab, baris judul boleh) -> (t, y)."""
    T, Y = [], []
    with open(path, "r", encoding="utf-8-sig") as f:
        for ln in f:
            ln = ln.strip().replace(";", ",").replace("\t", ",")
            if not ln:
                continue
            p = [q.strip().replace(",", ".") if False else q.strip() for q in ln.split(",")]
            try:
                T.append(float(p[0])); Y.append(float(p[1]))
            except (ValueError, IndexError):
                continue
    if len(T) < 2:
        raise ValueError("CSV profil butuh minimal 2 baris angka: waktu, setpoint_cm")
    o = np.argsort(T)
    return np.array(T)[o], np.array(Y)[o]


# ---------------------------------------------------------------------------
# SIMULATOR  (padanan firmware ESP32)
# ---------------------------------------------------------------------------
def default_params():
    """parameter bawaan (semua P[...] yang dibaca simulator)."""
    return dict(kp=0.0514, ki=0.0083, kd=0.005, base=base_for_v0(0.20), sp=15.0, noise=0.1, bias=2.0, wall=-1,
                ang=ANG_SIDE_CAD, front_th=15.0, turn=0.45, power=POWER_A,
                tau_m=0.15, running=True, escape=True, ksens=None, lost=True, lost_th=28.0,
                lost_fwd=0.22, umax=0.6, track=TRACK, Ts=TS, prof=dict(DEFAULT_PROF))


class Sim:
    """Padanan firmware ESP32: baca sensor -> filter EMA 0,5 -> PID -> PWM (dead-zone/MAX_DUTY)."""

    def __init__(self, world, P, seed=1, hist_len=3000):
        self.world, self.P = world, P
        self.rng = np.random.default_rng(seed)
        self.hist_len = hist_len
        self.reset()

    def sens_angle(self, name):
        a = self.P["ang"]
        return {"left": a, "front": 0.0, "right": -a}[name]

    def reset(self, pose=(0.0, 0.0, 0.0)):
        self.x, self.y, self.th = pose
        self.vl = self.vr = 0.0
        self.cl = self.cr = 0.0
        self.k, self.t = 0, 0.0
        self.sp_now = self._sp(0.0)
        self.iTerm, self.dFilt, self.fFilt, self.dPrev = 0.0, self.sp_now, 100.0, self.sp_now
        self.mode = "PID"
        self.turning, self.turn_n, self.lost_n = False, 0, 0
        self.collisions, self._in_col = 0, False
        self.stuck_n = self.esc_n = 0
        self.u = 0.0
        self.cmd = (0.0, 0.0)
        self.raw = {"left": 2.5, "front": 2.5, "right": 2.5}
        self.hit = {}
        self.roll_l = self.roll_r = 0.0                    # sudut putar roda [rad] (untuk gambar)
        self.caster_phi = self.roll_c = 0.0                # belok & putaran roda caster
        self.sum_sq, self.n_follow, self.max_err = 0.0, 0, 0.0
        self.cl_clear = self.world.clearance(self.x, self.y, self.th, FP)
        keys = ("t", "d", "dtrue", "u", "sp", "draw", "uc", "wl", "wr", "x", "y", "th", "mode")
        self.hist = {k: deque(maxlen=self.hist_len) for k in keys}

    def _sp(self, t):
        return setpoint_at(self.P.get("prof"), self.P["sp"], t)

    # ---- sensor
    def origin(self, name):
        ox, oy = SENS_POS[name]
        a = self.sens_angle(name)
        c, s = math.cos(self.th), math.sin(self.th)
        # titik asal sinar digeser 0,4 cm ke depan searah sinar (muka transduser)
        ox += 0.004 * math.cos(a); oy += 0.004 * math.sin(a)
        return self.x + ox * c - oy * s, self.y + ox * s + oy * c, self.th + a

    def read(self, name):
        px, py, a = self.origin(name)
        r = self.world.ray(px, py, a)
        self.hit[name] = (px, py, a, r)
        sig = self.P["noise"] / 100.0
        rn = r + (self.rng.normal(0, sig) if sig > 0 else 0.0)
        return min(max(rn, S_RMIN), S_RTIMEOUT)

    # ---- satu iterasi loop() firmware
    def control(self):
        P = self.P
        Ts = P.get("Ts", TS)
        wall = P["wall"]
        side_name = "left" if wall > 0 else "right"
        side = self.read(side_name)
        front = self.read("front")
        other = "right" if wall > 0 else "left"
        self.read(other)                                   # hanya untuk tampilan
        # timeout firmware: tidak ada gema -> 200 cm
        side_cm = 200.0 if side >= S_RTIMEOUT - 1e-3 else side * 100
        front_cm = 200.0 if front >= S_RTIMEOUT - 1e-3 else front * 100
        ksens = math.sin(self.sens_angle("left") if wall > 0 else -self.sens_angle("right")) \
            if P.get("ksens") is None else P["ksens"]
        d = min(max(side_cm * abs(ksens), 0.0), 40.0)
        self.d_raw = d
        self.dFilt = 0.5 * self.dFilt + 0.5 * d
        self.fFilt = 0.5 * self.fFilt + 0.5 * front_cm
        sp = self._sp(self.t)                              # setpoint pada saat ini (bisa berubah terhadap waktu)
        self.sp_now = sp
        # perlindungan simulasi: tertahan -> mundur (tidak ada di firmware, opsional)
        self.stuck_n = self.stuck_n + 1 if self._in_col else 0
        if P.get("escape", True) and self.stuck_n >= 5 and self.esc_n == 0:
            self.esc_n, self.stuck_n = 12, 0
        u = 0.0
        base = P["base"]
        lost = P.get("lost", True)
        if self.esc_n > 0:
            self.esc_n -= 1
            self.mode = "MUNDUR (lepas)"
            uL, uR = -0.5, -0.8
            self.iTerm = 0.0
            self.turning = False; self.lost_n = 0
        elif self.turning or self.fFilt < P["front_th"]:
            # belok di tempat sampai depan lega (histeresis) dan dinding terlihat lagi
            if not self.turning:
                self.turning, self.turn_n = True, 0
            self.turn_n += 1
            if (self.fFilt > P["front_th"] + 10.0 and self.dFilt < P["lost_th"]) or self.turn_n > 100:
                self.turning = False
                self.iTerm = 0.0
            self.mode = "BELOK (depan terhalang)"
            uL, uR = wall * P["turn"], -wall * P["turn"]
            self.iTerm = 0.0
            self.lost_n = 0
        elif lost and self.dFilt > P["lost_th"]:
            # tikungan luar: dinding hilang -> maju lurus dulu, lalu busur ke arah dinding
            self.lost_n += 1
            v0 = R_WHEEL * K6 * self._duty(base) * POWER[P["power"]]["vmot"] / 6.0
            nfwd = int(P["lost_fwd"] / max(v0 * Ts, 1e-3))
            self.mode = "DINDING HILANG (busur)"
            if self.lost_n < nfwd:
                uL = uR = base
            else:
                u_in = 0.35 * base
                if P.get("arc_fix", False) and self._duty(u_in) > 0.65 * self._duty(base):
                    u_in = 0.0                     # opsional: pada kecepatan rendah 0,35*base jatuh di dead-zone -> busur terlalu lebar
                uL, uR = (u_in, base) if wall > 0 else (base, u_in)
            self.iTerm = 0.0
        else:
            self.lost_n = 0
            self.mode = "PID"
            err = sp - self.dFilt                          # err>0: terlalu dekat dinding
            self.iTerm += P["ki"] * err * Ts
            self.iTerm = max(-0.3, min(0.3, self.iTerm))
            dTerm = -P["kd"] * (self.dFilt - self.dPrev) / Ts
            u = P["kp"] * err + self.iTerm + dTerm
            u = max(-P["umax"], min(P["umax"], u))
            self.uc = u                                    # keluaran PID (+ = menjauhi dinding), tanpa tanda sisi
            u *= wall
            uL = base + u / 2
            uR = base - u / 2
            true_d = self._true_perp(side_name)
            if true_d < 0.30:
                self.sum_sq += (100 * true_d - sp) ** 2
                self.n_follow += 1
                self.max_err = max(self.max_err, abs(100 * true_d - sp))
        if self.mode != "PID":
            self.uc = 0.0
        self.dPrev = self.dFilt
        self.u = u
        self.cmd = (uL, uR)
        h = self.hist
        h["t"].append(self.t); h["d"].append(self.dFilt); h["u"].append(u); h["uc"].append(self.uc)
        h["dtrue"].append(100 * self._true_perp(side_name)); h["sp"].append(sp); h["draw"].append(d)
        h["wl"].append(self.cl); h["wr"].append(self.cr)
        h["x"].append(self.x); h["y"].append(self.y); h["th"].append(self.th)
        h["mode"].append(0 if self.mode == "PID" else 1)

    def _true_perp(self, side_name):
        """jarak tegak lurus sebenarnya dari sensor ke dinding (untuk metrik, bukan untuk kontrol)."""
        px, py, a = self.origin(side_name)
        # sinar tegak lurus terhadap arah hadap robot (sisi kiri/kanan)
        return self.world.ray(px, py, self.th + (math.pi / 2 if side_name == "left" else -math.pi / 2), 1.0)

    def _duty(self, u):
        return duty_of(u, self.P["power"])

    def step(self):
        P = self.P
        nsub = max(1, int(round(P.get("Ts", TS) / DT)))
        if self.k % nsub == 0:
            if P.get("running", True):
                self.control()
            else:
                self.cmd = (0.0, 0.0)
        self.k += 1
        pw = POWER[P["power"]]
        dl, dr = self._duty(self.cmd[0]), self._duty(self.cmd[1])
        wl_ss = K6 * (dl * pw["vmot"]) / 6.0 * (1 - P["bias"] / 100.0)
        wr_ss = K6 * (dr * pw["vmot"]) / 6.0
        a = DT / P["tau_m"]
        self.cl += (wl_ss - self.cl) * a
        self.cr += (wr_ss - self.cr) * a
        self.roll_l += self.cl * DT; self.roll_r += self.cr * DT
        vl, vr = self.cl * R_WHEEL, self.cr * R_WHEEL
        v = 0.5 * (vl + vr); w = (vr - vl) / P.get("track", TRACK)
        # roda caster: bidang rodanya mengikuti arah gerak titik pivot, berputar sesuai kecepatan titik itu
        vcx, vcy = v, w * CASTER_X
        if math.hypot(vcx, vcy) > 0.004:
            beta = math.atan2(vcy, vcx)
            d1 = (beta - self.caster_phi + math.pi) % (2 * math.pi) - math.pi
            d2 = (beta + math.pi - self.caster_phi + math.pi) % (2 * math.pi) - math.pi
            self.caster_phi += (d1 if abs(d1) <= abs(d2) else d2) * (1.0 - math.exp(-DT / 0.12))
        self.roll_c += (vcx * math.cos(self.caster_phi) + vcy * math.sin(self.caster_phi)) / R_CASTER * DT
        nth = self.th + w * DT
        nx = self.x + v * math.cos(nth) * DT
        ny = self.y + v * math.sin(nth) * DT
        c_new = self.world.clearance(nx, ny, nth, FP)
        if c_new < 0 and c_new < self.cl_clear - 1e-9:
            c_rot = self.world.clearance(self.x, self.y, nth, FP)
            if c_rot >= 0 or c_rot >= self.cl_clear - 1e-9:
                self.th, self.cl_clear = nth, c_rot
            if not self._in_col:
                self.collisions += 1
            self._in_col = True
        else:
            self.x, self.y, self.th, self.cl_clear = nx, ny, nth, c_new
            self._in_col = False
        self.t += DT
        self.vl, self.vr = vl, vr

    @property
    def rms(self):
        return math.sqrt(self.sum_sq / self.n_follow) if self.n_follow else 0.0


# ---------------------------------------------------------------------------
# Poses awal
# ---------------------------------------------------------------------------
def straight_x0(length=STRAIGHT_LEN):
    return -(length / 2 - 1.5)


def start_pose(wall, sp_cm, err_cm=0.0, x0=None, length=STRAIGHT_LEN):
    """pose awal sejajar dinding pada lintasan lurus (sensor samping sejarak sp+err dari dinding)."""
    x0 = straight_x0(length) if x0 is None else x0
    off = 0.8 - T_WALL / 2 - (sp_cm + err_cm) / 100 - SIDE_Y
    return (x0, off if wall > 0 else -off, 0.0)


STARTS_LABIRIN = {
    "1  kiri-bawah": (-1.2525, -1.0, math.pi / 2),
    "2  kanan-atas": (1.20, 1.0, math.pi),
}


def labirin_start(wall, track_idx):
    if wall > 0:
        return STARTS_LABIRIN["1  kiri-bawah"] if track_idx == 0 else STARTS_LABIRIN["2  kanan-atas"]
    return (-0.5424, -1.0, math.pi / 2) if track_idx == 0 else (0.0651, 1.0, math.pi / 2)


def _const(P, **kw):
    """salinan P dengan setpoint konstan (untuk uji ZN / step)."""
    Q = dict(P)
    Q["prof"] = dict(DEFAULT_PROF)
    Q.update(kw)
    return Q


# ---------------------------------------------------------------------------
# Ziegler-Nichols otomatis (metode ultimate gain pada lintasan lurus)
# ---------------------------------------------------------------------------
def _osc_test(P, kp, T=45.0, err0=3.0):
    world = World("lurus")
    Q = _const(P, kp=kp, ki=0.0, kd=0.0, noise=0.0, bias=0.0, running=True, escape=False)
    s = Sim(world, Q)
    sp = Q["sp"]
    wall = Q["wall"]
    s.reset(start_pose(wall, sp, err0))
    s.dFilt = sp + err0; s.dPrev = s.dFilt
    n = int(T / DT)
    for _ in range(n):
        s.step()
        if s.collisions:
            return "tumbuh", None, s
    t = np.array(s.hist["t"]); d = np.array(s.hist["dtrue"]) - sp
    m = t > 10.0
    t, d = t[m], d[m]
    if len(t) < 20:
        return "stabil", None, s
    # ekstrema lokal
    pk = [(t[i], d[i]) for i in range(1, len(d) - 1)
          if (d[i] > d[i - 1] and d[i] >= d[i + 1]) or (d[i] < d[i - 1] and d[i] <= d[i + 1])]
    amp = np.array([abs(p[1]) for p in pk])
    if len(amp) < 4 or amp.max() < 0.15:
        return "stabil", None, s
    first = amp[:3].mean(); last = amp[-3:].mean()
    rho = last / max(first, 1e-9)
    # periode dari lintasan nol terakhir
    zc = [t[i] for i in range(1, len(d)) if d[i - 1] < 0 <= d[i]]
    Pu = float(np.mean(np.diff(zc[-6:]))) if len(zc) >= 3 else None
    if rho > 0.95 and last > 0.4:
        return "tumbuh", Pu, s
    return "meluruh", Pu, s


def zn_search(P, log=None, kp_start=0.004, kp_max=3.0):
    """cari Ku (penguatan kritis) & Pu (periode osilasi) dengan hanya kontrol P."""
    lo, hi, Pu_hi = None, None, None
    kp = kp_start
    while kp <= kp_max:
        st, Pu, _ = _osc_test(P, kp)
        if log: log(f"Kp={kp:.4f}: {st}")
        if st == "tumbuh":
            hi, Pu_hi = kp, Pu
            break
        lo = kp
        kp *= 2.0                                         # tahap kasar: ganda-kan (dulu x1,35 -> 2x lebih banyak uji)
    if hi is None:
        return None
    if lo is None:
        lo = hi / 2.0
    for _ in range(10):                                   # bisection
        mid = 0.5 * (lo + hi)
        st, Pu, _ = _osc_test(P, mid)
        if log: log(f"Kp={mid:.4f}: {st}")
        if st == "tumbuh":
            hi, Pu_hi = mid, Pu if Pu else Pu_hi
        else:
            lo = mid
        if hi / lo < 1.03:
            break
    return hi, Pu_hi


ZN_RULES = {
    "ZN klasik": (0.60, 0.50, 0.125),
    "ZN some overshoot": (0.33, 0.50, 1 / 3),
    "ZN no overshoot": (0.20, 0.50, 1 / 3),
    "ZN modifikasi (saran)": (0.33, 2.0, 1 / 3),
}


def zn_gains(Ku, Pu, rule):
    a, ti, td = ZN_RULES[rule]
    kp = a * Ku
    Ti, Td = ti * Pu, td * Pu
    return kp, kp / Ti, kp * Td, Ti, Td


def step_test(P, dref=5.0, T=26.0, t_step=4.0):
    """uji step setpoint pada lintasan lurus: setpoint naik dref cm pada t_step. Kembalikan metrik respons."""
    world = World("lurus")
    Q = _const(P, running=True, escape=False)
    sp0 = Q["sp"]; wall = Q["wall"]
    Q["prof"] = dict(kind="Step", amp=dref, t0=t_step)
    s = Sim(world, Q)
    s.reset(start_pose(wall, sp0))
    s.dFilt = sp0; s.dPrev = sp0
    for _ in range(int(T / DT)):
        s.step()
        if s.collisions:
            return dict(result="Tabrak", os=None, ts=s.t - t_step, osc=None)
    t = np.array(s.hist["t"]); y = np.array(s.hist["dtrue"])
    y0 = y[(t > t_step - 1.0) & (t <= t_step)].mean()
    final = y[t > T - 3.0].mean()
    m = t > t_step
    tt, yy = t[m], y[m]
    rise = final - y0
    if abs(rise) < 0.5 * abs(dref):
        return dict(result="Galat", os=None, ts=T - t_step, osc=None)
    os_ = max(0.0, (yy.max() - final) / rise * 100.0) if rise > 0 else max(0.0, (final - yy.min()) / -rise * 100.0)
    band = max(0.05 * abs(rise), 0.25)
    out = np.where(np.abs(yy - final) > band)[0]
    ts = (tt[out[-1]] - t_step) if len(out) else 0.0
    e = yy - final
    e = e[np.abs(e) > 0.1 * abs(dref)]
    osc = int(np.sum(np.diff(np.sign(e)) != 0) // 2) if len(e) > 2 else 0
    tail = np.abs(y[t > T - 3.0] - final).max()
    res = "Stabil" if (tail < 0.25 * abs(dref) and ts < T - t_step - 2.0) else "Osilasi"
    return dict(result=res, os=os_, ts=ts, osc=osc, t=(t - t_step).tolist(), y=y.tolist(), sp0=sp0, dref=dref)


# ---------------------------------------------------------------------------
# MODEL ANALITIS DARI LAPORAN  (physical modeling; parameter motor = ASUMSI, bukan hasil ukur)
# ---------------------------------------------------------------------------
REPORT = dict(r=0.0325, L=0.183, v0=0.20, Vm=6.0, Ra=6.0, La=0.0005, Kt=0.025, Ke=0.025, J=0.00015, b=0.001,
              zeta=0.8, wn=2.0, p3=5.0)


def report_model(**over):
    """Gm(s) motor DC, Gp(s) plant lateral dan PID pole-placement seperti pada laporan (hitung ulang numerik)."""
    R = dict(REPORT); R.update(over)
    D2 = R["La"] * R["J"]
    D1 = R["La"] * R["b"] + R["Ra"] * R["J"]
    D0 = R["Ra"] * R["b"] + R["Kt"] * R["Ke"]
    Kdc = R["Kt"] / D0                                       # rad/s per volt
    poles = np.roots([D2, D1, D0])
    B = R["v0"] * R["r"] / R["L"] * R["Kt"]
    out = dict(D2=D2, D1=D1, D0=D0, B=B, Kdc=Kdc, motor_poles=[float(np.real(p)) for p in poles],
               tau_dom=float(-1 / max(poles.real)),
               K_lat=R["v0"] * R["r"] / R["L"])
    # pole placement:  D2 s^4 + D1 s^3 + (D0 + B Kd) s^2 + B Kp s + B Ki
    z, wn, p3 = R["zeta"], R["wn"], R["p3"]
    p4 = D1 / D2 - (2 * z * wn + p3)
    Pd = np.polymul(np.polymul([1, p3], [1, p4]), [1, 2 * z * wn, wn ** 2])
    out.update(p4=float(p4), Kp=D2 * Pd[3] / B, Ki=D2 * Pd[4] / B, Kd=(D2 * Pd[2] - D0) / B)
    return out


# ---------------------------------------------------------------------------
# UTILITAS NUMERIK (tanpa scipy)
# ---------------------------------------------------------------------------
def nelder_mead(f, x0, step=0.3, iters=220, tol=1e-6):
    n = len(x0)
    S = [np.array(x0, float)]
    for i in range(n):
        x = np.array(x0, float); x[i] += step
        S.append(x)
    F = [f(x) for x in S]
    for _ in range(iters):
        o = np.argsort(F); S = [S[i] for i in o]; F = [F[i] for i in o]
        if abs(F[-1] - F[0]) < tol * (1 + abs(F[0])):
            break
        c = np.mean(S[:-1], axis=0)
        xr = c + (c - S[-1]); fr = f(xr)
        if fr < F[0]:
            xe = c + 2 * (c - S[-1]); fe = f(xe)
            S[-1], F[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < F[-2]:
            S[-1], F[-1] = xr, fr
        else:
            xc = c + 0.5 * ((xr if fr < F[-1] else S[-1]) - c); fc = f(xc)
            if fc < min(fr, F[-1]):
                S[-1], F[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    S[i] = S[0] + 0.5 * (S[i] - S[0]); F[i] = f(S[i])
    o = int(np.argmin(F))
    return S[o], F[o]


def fit_percent(y, yhat):
    y = np.asarray(y, float); yhat = np.asarray(yhat, float)
    den = np.linalg.norm(y - y.mean())
    return float(100.0 * (1.0 - np.linalg.norm(y - yhat) / den)) if den > 1e-12 else 0.0


def iv_2sls(X, Y, Z):
    """Instrumental variable (2SLS): menghilangkan bias akibat derau pengukuran pada regresor (errors-in-variables).
    Instrumen Z harus berkorelasi dengan X tetapi tidak dengan derau pengukuran."""
    Xh = Z @ np.linalg.lstsq(Z, X, rcond=None)[0]
    th = np.linalg.lstsq(Xh, Y, rcond=None)[0]
    return th


# ---------------------------------------------------------------------------
# IDENTIFIKASI 1 :  MOTOR  (perintah u  ->  kecepatan sudut roda)
# ---------------------------------------------------------------------------
def motor_experiment(P, seed=11, h=0.02, tach_noise=0.4):
    """Percobaan motor tunggal: (A) anak tangga u = 0,1 ... 1,0 untuk penguatan statis, (B) PRBS u in {0,35 ; 0,85}
    untuk dinamika.  Keluaran = kecepatan sudut roda terukur (tachometer / video, derau tach_noise rad/s)."""
    rng = np.random.default_rng(seed)
    pw = POWER[P["power"]]
    tau = P["tau_m"]
    k = K6 * pw["vmot"] / 6.0
    # jadwal u(t)
    levels = list(np.arange(0.1, 1.001, 0.1)) + list(np.arange(0.9, 0.0999, -0.2))
    seg, t_static = [], 0.0
    for lv in levels:
        seg += [(lv, 1.4)]
    t_static = sum(d for _, d in seg)
    bits = rng.choice([0.35, 0.85], size=48)
    for b in bits:
        seg.append((float(b), 0.6))
    tt, uu, ph = [], [], []
    t = 0.0
    for i, (lv, dur) in enumerate(seg):
        n = int(round(dur / h))
        for _ in range(n):
            tt.append(t); uu.append(lv); ph.append(0 if t < t_static else 1); t += h
    tt, uu, ph = np.array(tt), np.array(uu), np.array(ph)
    # simulasi dengan langkah DT (sama dengan Sim.step) dan cuplik tiap h
    w, ws = 0.0, []
    sub = int(round(h / DT))
    for u in uu:
        ws.append(w)                                          # keluaran dicuplik SEBELUM u(k) bekerja (u(k) -> w(k+1))
        ss = k * duty_of(float(u), P["power"])
        for _ in range(sub):
            w += (ss - w) * (DT / tau)
    ws = np.array(ws)
    wm = ws + rng.normal(0, tach_noise, len(ws))
    return dict(t=tt, u=uu, w=wm, w_true=ws, phase=ph, h=h, t_static=t_static)


def identify_motor(P, seed=11, tach_noise=0.4):
    """Identifikasi motor: penguatan statis a (rad/s per satuan u), offset b, konstanta waktu tau (ARX orde-1)."""
    ex = motor_experiment(P, seed=seed, tach_noise=tach_noise)
    t, u, w, h = ex["t"], ex["u"], ex["w"], ex["h"]
    # --- (A) statis : rata-rata 0,5 s terakhir tiap anak tangga
    stat = []
    i0 = 0
    ns = int(round(1.4 / h))
    for _ in range(int(round(ex["t_static"] / 1.4))):
        sl = slice(i0 + ns - int(0.5 / h), i0 + ns)
        stat.append((float(u[sl].mean()), float(w[sl].mean())))
        i0 += ns
    su, sw = np.array(stat).T
    A = np.vstack([su, np.ones_like(su)]).T
    (a_gain, b_off), *_ = np.linalg.lstsq(A, sw, rcond=None)
    # --- (B) dinamik : ARX  w[k+1] = al w[k] + be u[k] + ga
    m = ex["phase"] == 1
    wk, uk = w[m], u[m]
    Y = wk[1:]
    X = np.vstack([wk[:-1], uk[:-1], np.ones(len(wk) - 1)]).T
    nl = 8                                               # instrumen: u(k), u(k-1) ... u(k-7)  (input bebas derau ukur)
    Z = np.vstack([np.roll(uk[:-1], i) for i in range(nl)] + [np.ones(len(wk) - 1)]).T[nl:]
    th = iv_2sls(X[nl:], Y[nl:], Z)
    al, be, ga = th
    r = Y[nl:] - X[nl:] @ th
    sig2 = (r @ r) / max(len(r) - 3, 1)
    Xh = Z @ np.linalg.lstsq(Z, X[nl:], rcond=None)[0]
    se = np.sqrt(np.diag(sig2 * np.linalg.inv(Xh.T @ Xh)))
    tau = -h / math.log(al) if 0 < al < 1 else float("nan")
    Kdyn = be / (1 - al)
    # simulasi model bebas dari kondisi awal pertama
    wh = [wk[0]]
    for i in range(len(uk) - 1):
        wh.append(al * wh[-1] + be * uk[i] + ga)
    wh = np.array(wh)
    pw = POWER[P["power"]]
    truth = dict(a=K6 * pw["vmot"] / 6.0 * (pw["max_duty"] - pw["dead"]), b=K6 * pw["vmot"] / 6.0 * pw["dead"],
                 tau=P["tau_m"])
    rep = report_model()
    out = dict(a=float(a_gain), b=float(b_off), tau=float(tau), K_dyn=float(Kdyn), alpha=float(al), beta=float(be),
               gamma=float(ga), alpha_se=float(se[0]), h=h, fit=fit_percent(wk, wh),
               K_per_V=float(a_gain / ((pw["max_duty"] - pw["dead"]) * pw["vmot"])),
               K_per_V_report=float(rep["Kdc"]), tau_report=float(rep["tau_dom"]), truth=truth, t_static=float(ex["t_static"]),
               t=t.tolist(), u=u.tolist(), w=w.tolist(), t_dyn=t[m].tolist(), w_dyn=wk.tolist(), w_model=wh.tolist(),
               static_u=su.tolist(), static_w=sw.tolist())
    return out


# ---------------------------------------------------------------------------
# IDENTIFIKASI 2 :  DINAMIKA LATERAL  (keluaran PID uc  ->  jarak ke dinding)  pada loop tertutup
# ---------------------------------------------------------------------------
def lateral_experiment(P, T=90.0, amp=3.0, bit=4.0, seed=5, hist_len=None, track="lurus"):
    """Jalankan lintasan lurus dengan PID yang sedang dipakai; setpoint dieksitasi PRBS (+-amp cm, lebar bit 'bit' s).
    Data yang dicatat per periode kontrol: setpoint, keluaran PID uc, jarak mentah (sebelum EMA)."""
    Q = _const(P, running=True, escape=False)
    Q["prof"] = dict(kind="PRBS", amp=amp, period=bit, t0=3.0, seed=seed)
    L = max(STRAIGHT_LEN, 1.0)
    world = World("lurus", L)
    s = Sim(world, Q, seed=seed + 100, hist_len=hist_len)
    s.reset(start_pose(Q["wall"], Q["sp"], 0.0))
    s.dFilt = Q["sp"]; s.dPrev = s.dFilt
    n = int(T / DT)
    for _ in range(n):
        s.step()
        if s.collisions:
            break
        if s.x > L / 2 - 0.5:
            break
    h = {k: np.array(v) for k, v in s.hist.items()}
    ok = s.collisions == 0 and h["t"][-1] > 0.9 * T
    return dict(t=h["t"], sp=h["sp"], uc=h["uc"], y=h["draw"], yf=h["d"], ytrue=h["dtrue"], mode=h["mode"],
                Ts=Q.get("Ts", TS), ok=bool(ok), collisions=int(s.collisions), x_end=float(s.x))


def _arx_fit(y, u, na, nb, nk, intercept=True, r=None, nlag=12):
    """ARX(na,nb,nk):  y(k) = -a1 y(k-1) ... + b1 u(k-nk) ... + c.
    r=None -> kuadrat terkecil biasa;  r = sinyal eksitasi (setpoint) -> metode IV (instrumen = r(k-1..k-nlag)),
    cocok untuk data loop tertutup berderau."""
    y = np.asarray(y, float); u = np.asarray(u, float)
    n0 = max(na, nb + nk - 1, (nlag if r is not None else 0))
    N = len(y)
    ks = np.arange(n0, N)
    cols = [-y[ks - i] for i in range(1, na + 1)] + [u[ks - nk - j] for j in range(nb)]
    if intercept:
        cols.append(np.ones(len(ks)))
    X = np.vstack(cols).T
    Y = y[ks]
    if r is None:
        th = np.linalg.lstsq(X, Y, rcond=None)[0]
    else:
        r = np.asarray(r, float)
        Z = np.vstack([r[ks - i] for i in range(1, nlag + 1)] + [np.ones(len(ks))]).T
        th = iv_2sls(X, Y, Z)
    resid = Y - X @ th
    a = th[:na]; b = th[na:na + nb]; c = th[na + nb] if intercept else 0.0
    return a, b, float(c), resid, n0


def arx_sim(a, b, c, u, y0, nk, N=None):
    """simulasi bebas ARX dari riwayat awal y0 (panjang na)."""
    na, nb = len(a), len(b)
    N = len(u) if N is None else N
    y = list(y0)
    for k in range(len(y0), N):
        v = c - sum(a[i] * y[k - 1 - i] for i in range(na))
        for j in range(nb):
            idx = k - nk - j
            if idx >= 0:
                v += b[j] * u[idx]
        y.append(v)
    return np.array(y)


def model_cl_sim(model, gains, sp, Ts, Q, gain_mult=1.0, extra_delay=0):
    """Simulasi LOOP TERTUTUP model hasil identifikasi + kontroler persis seperti firmware (EMA 0,5, PID, clamp).
    sp : deret setpoint tiap periode kontrol [cm].  Mengembalikan (y, uc)."""
    a, b, c, nk = model["a"], model["b"], model["c"], model["nk"] + extra_delay
    na, nb = len(a), len(b)
    kp, ki, kd = gains
    umax = Q.get("umax", 0.6)
    N = len(sp)
    ssum = float(np.sum(b))
    u_eq = -c / ssum if abs(ssum) > 1e-12 else 0.0
    u_eq = max(-umax, min(umax, u_eq))
    y = np.full(N + 5, float(sp[0])); uh = np.full(N + 5, u_eq)
    dF = float(sp[0]); dprev = dF; it = 0.0
    out_y = np.zeros(N); out_u = np.zeros(N)
    # ARX dengan intercept: pada kondisi tunak y = sp0 dan u = u_eq  ->  c harus diselaraskan (offset di-nol-kan)
    c_eff = -(sum(b) * u_eq)                              # menjaga titik kerja awal diam
    for k in range(N):
        d = min(max(y[k], 0.0), 40.0)
        dF = 0.5 * dF + 0.5 * d
        err = sp[k] - dF
        it = max(-0.3, min(0.3, it + ki * err * Ts))
        u = kp * err + it - kd * (dF - dprev) / Ts
        u = max(-umax, min(umax, u))
        dprev = dF
        uh[k] = u; out_y[k] = y[k]; out_u[k] = u
        # y[k+1]
        v = c_eff - sum(a[i] * y[k - i] if k - i >= 0 else a[i] * y[0] for i in range(na))
        for j in range(nb):
            idx = k + 1 - nk - j
            v += gain_mult * b[j] * (uh[idx] if idx >= 0 else u_eq)
        y[k + 1] = v
        if abs(v) > 1e4:
            out_y[k + 1:] = 1e4
            break
    return out_y, out_u


def identify_lateral(P, T=90.0, amp=3.0, bit=4.0, seed=5, orders=((2, 1, 1),), validate=True):
    """Struktur bawaan: ARX (na=2, nb=1, nk=1) = plant 0 zero & 2 pole, G(z)=b1/(z^2+a1 z+a2), sama dengan skrip MATLAB
    wf_tuning.m. Struktur lain bisa dicoba lewat argumen orders=((2,2,1),(3,2,1),...).
    Identifikasi dinamika lateral robot (keluaran PID uc -> jarak sensor ke dinding) pada data LOOP TERTUTUP.
    Eksitasi = setpoint PRBS; estimator = ARX dengan metode IV (instrumen = setpoint).  Orde dipilih otomatis dari
    beberapa kandidat (na,nb,nk) berdasarkan kecocokan simulasi loop tertutup pada eksperimen validasi terpisah."""
    ex = lateral_experiment(P, T=T, amp=amp, bit=bit, seed=seed)
    if not ex["ok"]:
        return dict(ok=False, reason=("Robot menabrak / keluar lintasan pada eksperimen (tabrakan=%d). Turunkan Kp atau "
                                       "jalankan ZN dulu agar loop tertutup stabil." % ex["collisions"]), exp=ex)
    t, y, u, sp, Ts = ex["t"], ex["y"], ex["uc"], ex["sp"], ex["Ts"]
    m = t > 2.0
    y_, u_, sp_ = y[m], u[m], sp[m]
    gains = (P["kp"], P["ki"], P["kd"])
    ev = lateral_experiment(P, T=min(T, 60.0), amp=amp, bit=bit * 0.75, seed=seed + 17) if validate else None
    mv = (ev["t"] > 2.0) if (ev is not None and ev["ok"]) else None
    best = None
    tried = []
    for (na, nb, nk) in orders:
        a, b, c, resid, n0 = _arx_fit(y_, u_, na, nb, nk, r=sp_)
        model = dict(a=list(map(float, a)), b=list(map(float, b)), c=c, nk=nk, Ts=Ts, na=na, nb=nb)
        fit_cl, val = None, None
        if mv is not None:
            spv = ev["sp"][mv]; yv = ev["y"][mv]
            ysim, _ = model_cl_sim(model, gains, spv, Ts, P)
            fit_cl = fit_percent(yv, ysim)
            val = dict(t=ev["t"][mv].tolist(), y=yv.tolist(), y_model=ysim.tolist(), sp=spv.tolist())
        tried.append(dict(order=[na, nb, nk], fit_cl=fit_cl))
        score = -1e9 if fit_cl is None else fit_cl
        if best is None or score > best[0]:
            best = (score, model, resid, n0, fit_cl, val)
    _, model, resid, n0, fit_cl, val = best
    fit1 = fit_percent(y_[n0:], y_[n0:] - resid)
    a, b = np.array(model["a"]), np.array(model["b"])
    Ts_ = Ts
    zp = np.roots(np.concatenate([[1.0], a]))
    sp_poles = [complex(np.log(complex(z)) / Ts_) for z in zp]
    tau_est = None
    real_stable = [p.real for p in sp_poles if abs(p.imag) < 1e-6 and p.real < -0.5]
    if real_stable:
        tau_est = float(-1.0 / max(real_stable))
    v0 = v0_of_base(P["base"], P["power"])
    return dict(ok=True, model=model, fit_1step=fit1, fit_cl=fit_cl, tried=tried,
                poles_z=[[float(z.real), float(z.imag)] for z in zp], poles_s=[[p.real, p.imag] for p in sp_poles],
                tau_est=tau_est, v0=float(v0), n=int(len(y_)), Ts=Ts_,
                exp=dict(t=t.tolist(), sp=sp.tolist(), uc=u.tolist(), y=y.tolist()), val=val,
                nk=model["nk"], resid_std=float(np.std(resid)), setup=dict(T=T, amp=amp, bit=bit, seed=seed))


# ---------------------------------------------------------------------------
# TUNING PID DARI MODEL HASIL IDENTIFIKASI  (optimasi pada simulasi loop tertutup, uji kekokohan)
# ---------------------------------------------------------------------------
def _cl_cost(model, gains, Ts, Q, dref=3.0, Tend=28.0):
    n = int(Tend / Ts)
    sp = np.full(n, 15.0); sp[int(2.0 / Ts):] += dref
    J, worst = 0.0, 0.0
    for gm, dl in ((1.0, 0), (1.4, 0), (0.7, 0), (1.0, 1)):
        y, u = model_cl_sim(model, gains, sp, Ts, Q, gain_mult=gm, extra_delay=dl)
        if not np.all(np.isfinite(y)) or np.abs(y).max() > 200:
            return 1e6
        e = sp - y
        t = np.arange(n) * Ts
        itae = float(np.sum(t * np.abs(e)) * Ts) / 100.0
        os_ = max(0.0, (y.max() - sp[-1]) / dref) if dref > 0 else 0.0
        tail = float(np.abs(e[-int(4.0 / Ts):]).mean())
        chat = float(np.sum(np.abs(np.diff(u)))) * 0.2
        w = 1.0 if (gm == 1.0 and dl == 0) else 0.5
        J += w * (itae + 40.0 * max(0.0, os_ - 0.15) ** 2 + 8.0 * tail + 0.15 * chat)
        worst = max(worst, os_)
    return J


def tune_from_model(P, ident, start=None, verbose=None):
    """Cari Kp, Ki, Kd yang meminimalkan ITAE + penalti overshoot pada model hasil identifikasi,
    diuji pada penguatan x0,7 / x1,4 dan tunda tambahan 1 periode (kekokohan)."""
    model = ident["model"]; Ts = ident["Ts"]
    x0 = np.log(np.array(start if start else [max(P["kp"], 1e-3), max(P["ki"], 1e-3), max(P["kd"], 1e-3)]))

    def f(x):
        g = np.exp(np.clip(x, math.log(1e-5), math.log(4.0)))
        return _cl_cost(model, tuple(g), Ts, P)

    best, fb = nelder_mead(f, x0, step=0.5, iters=260)
    g = np.exp(np.clip(best, math.log(1e-5), math.log(4.0)))
    gains = tuple(float(v) for v in g)
    # metrik pada model nominal
    n = int(28.0 / Ts); sp = np.full(n, 15.0); sp[int(2.0 / Ts):] += 3.0
    y, u = model_cl_sim(model, gains, sp, Ts, P)
    e_ = y[int(2.0 / Ts):] - 18.0
    os_ = float(max(0.0, (y.max() - 18.0) / 3.0 * 100.0))
    band = np.where(np.abs(e_) > 0.15)[0]
    ts = float((band[-1] + 1) * Ts) if len(band) else 0.0
    return dict(kp=gains[0], ki=gains[1], kd=gains[2], cost=float(fb), os_pred=os_, ts_pred=ts,
                y=y.tolist(), sp=sp.tolist(), t=(np.arange(n) * Ts).tolist())


# ---------------------------------------------------------------------------
# PLANT DOMAIN s  (0 zero, 2 pole)  -- padanan wf_tuning.m / wf_tuning.mdl
# ---------------------------------------------------------------------------
TF_PID_S = 0.03            # konstanta filter turunan PID kontinu  C(s) = kp + ki/s + kd s/(Tf s+1)


def _cl_step_s(K, p1, p2, g, Tf=TF_PID_S, T=12.0, dref=3.0, h=0.002):
    """step loop tertutup G(s)=K/((s-p1)(s+p2)) + PID kontinu (Euler halus). Kembalikan y."""
    kp, ki, kd = g
    n = int(T / h); y = 0.0; v = 0.0; it = 0.0; xd = 0.0; out = np.empty(n)
    for k in range(n):
        e = dref - y
        it += ki * e * h
        xd += h * (kd * e - xd) / Tf                     # kd*s/(Tf s+1): d = (kd e - xd)/Tf
        ud = (kd * e - xd) / Tf
        u = kp * e + it + ud
        a = K * u - (p2 - p1) * v + p1 * p2 * y           # y'' = K u - (p2-p1) y' + p1 p2 y
        y += h * v; v += h * a
        out[k] = y
        if abs(y) > 1e3:
            out[k:] = 1e3; break
    return out


def plant_s_from_model(model, Ts=None, gains_ref=((0.06, 0.02, 0.0125), (0.0535, 0.0158, 0.0159)), Tf=TF_PID_S):
    """Ubah model ARX diskrit (2 pole, 0 zero) ke G(s)=K/((s-p1)(s+p2)): pole s=ln(z)/Ts, K dicocokkan ke respons
    loop tertutup model diskrit (kontroler firmware).  Kembalikan dict(K, p1, p2, num, den)."""
    Ts = model.get("Ts", TS) if Ts is None else Ts
    zp = np.roots([1.0] + list(model["a"]))
    ps = np.sort(np.real(np.log(zp.astype(complex)) / Ts))[::-1]          # p1 (tak stabil) , -p2
    p1, p2 = float(ps[0]), float(-ps[1])
    n = int(28.0 / Ts); sp = np.full(n, 15.0); sp[int(2.0 / Ts):] += 3.0
    nn = int(12.0 / Ts)
    refs = [model_cl_sim(model, g, sp, Ts, dict(umax=0.6))[0][int(2.0 / Ts):int(2.0 / Ts) + nn] - 15.0 for g in gains_ref]
    tt = np.arange(nn) * Ts

    def f(x):
        K = abs(float(x[0])); e = 0.0
        for g, rf in zip(gains_ref, refs):
            y = _cl_step_s(K, p1, p2, g, Tf=Tf)
            e += float(np.mean((np.interp(tt, np.arange(len(y)) * 0.002, y) - rf) ** 2))
            if not np.isfinite(e):
                return 1e6
        return e
    best, fb = nelder_mead(f, [300.0], step=100.0, iters=60)
    K = abs(float(best[0]))
    return dict(K=K, p1=p1, p2=p2, num=[K], den=[1.0, p2 - p1, -p1 * p2], Tf=Tf, fit_mse=float(fb))


# ---------------------------------------------------------------------------
# PERCOBAAN TERPADU (dipakai GUI & MATLAB)
# ---------------------------------------------------------------------------
def run_sim(P=None, T=60.0, track="lurus", seed=1, hist_len=None):
    """jalankan simulasi tanpa GUI.  track: 'lurus' | 'labirin1' | 'labirin2'."""
    P = dict(default_params(), **(P or {}))
    if isinstance(P.get("prof"), dict):
        P["prof"] = dict(DEFAULT_PROF, **P["prof"])
    if track == "lurus":
        world = World("lurus"); pose = start_pose(P["wall"], P["sp"])
    else:
        world = World("labirin"); pose = labirin_start(P["wall"], 0 if track.endswith("1") else 1)
    s = Sim(world, P, seed=seed, hist_len=hist_len)
    s.reset(pose); s.dFilt = s.sp_now; s.dPrev = s.dFilt
    for _ in range(int(T / DT)):
        s.step()
        if track == "lurus" and abs(s.x) > STRAIGHT_LEN / 2 - 0.3:
            break
    h = {k: np.array(v) for k, v in s.hist.items()}
    h["sim"] = s
    return h


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items() if k not in ("sim",)}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, complex):
        return [o.real, o.imag]
    return o


def export_run(prefix, data, params=None, meta=None):
    """tulis <prefix>.csv (deret waktu), <prefix>.json (parameter + metrik) dan <prefix>.mat (bila scipy ada)."""
    cols = [k for k in ("t", "sp", "d", "draw", "dtrue", "u", "uc", "wl", "wr", "x", "y", "th", "mode") if k in data]
    A = np.vstack([np.asarray(data[k], float) for k in cols]).T
    with open(prefix + ".csv", "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for row in A:
            f.write(",".join("%.6g" % v for v in row) + "\n")
    info = dict(columns=cols, params=_jsonable(params or {}), meta=_jsonable(meta or {}), n=int(len(A)))
    with open(prefix + ".json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    mat = None
    try:
        from scipy.io import savemat
        d = {k: np.asarray(data[k], float) for k in cols}
        d["params_json"] = json.dumps(info["params"])
        savemat(prefix + ".mat", d)
        mat = prefix + ".mat"
    except Exception:  # noqa
        pass
    return dict(csv=prefix + ".csv", json=prefix + ".json", mat=mat)


# ---------------------------------------------------------------------------
# JEMBATAN MATLAB
#   (1) MATLAB -> Python :  out = char(py.wf_core.api_json(jsonencode(req)))   (lihat matlab/wf_py_call.m)
#   (2) Python -> MATLAB :  MatlabLink (matlab.engine)  - opsional
#   (3) berkas           :  export_run(...) lalu jalankan wf_main.m ;  hasil dibaca kembali dari wf_result.json
# ---------------------------------------------------------------------------
def api_json(request_json):
    """Satu pintu panggilan untuk MATLAB.  Masukan & keluaran = string JSON.
    request: {"action": "defaults|run|id_motor|id_lateral|tune|zn|report_model|step", "params": {...}, ...}"""
    try:
        req = json.loads(request_json) if isinstance(request_json, str) else dict(request_json)
        act = req.get("action", "defaults")
        P = dict(default_params(), **(req.get("params") or {}))
        if isinstance(P.get("prof"), dict):
            P["prof"] = dict(DEFAULT_PROF, **P["prof"])
        if act == "defaults":
            out = dict(params=default_params(), power_profiles=POWER, K6=K6, R_WHEEL=R_WHEEL, TRACK=TRACK,
                       profiles=PROFILE_KINDS)
        elif act == "run":
            h = run_sim(P, T=float(req.get("T", 60.0)), track=req.get("track", "lurus"), seed=int(req.get("seed", 1)))
            s = h["sim"]
            out = dict(data={k: h[k] for k in h if k != "sim"}, collisions=s.collisions, rms=s.rms, max_err=s.max_err)
        elif act == "id_motor":
            out = identify_motor(P, seed=int(req.get("seed", 11)))
        elif act == "id_lateral":
            out = identify_lateral(P, T=float(req.get("T", 90.0)), amp=float(req.get("amp", 3.0)),
                                   bit=float(req.get("bit", 4.0)), seed=int(req.get("seed", 5)))
        elif act == "tune":
            idn = identify_lateral(P, T=float(req.get("T", 90.0)), amp=float(req.get("amp", 3.0)),
                                   bit=float(req.get("bit", 4.0)), seed=int(req.get("seed", 5)), validate=False)
            out = dict(ident=idn)
            if idn.get("ok"):
                out["tune"] = tune_from_model(P, idn)
        elif act == "zn":
            r = zn_search(_const(P), kp_start=0.02, kp_max=4.0)
            out = dict(Ku=None if r is None else r[0], Pu=None if r is None else r[1])
        elif act == "step":
            out = step_test(P, dref=float(req.get("dref", 5.0)))
        elif act == "report_model":
            out = report_model()
        else:
            out = dict(error="action tidak dikenal: " + str(act))
        return json.dumps(_jsonable(out))
    except Exception as e:  # noqa
        import traceback
        return json.dumps(dict(error=str(e), trace=traceback.format_exc()))


def matlab_engine_available():
    try:
        import matlab.engine  # noqa
        return True
    except Exception:  # noqa
        return False


class MatlabLink:
    """Python -> MATLAB lewat MATLAB Engine API for Python (pip install matlabengine, atau
    cd <matlabroot>/extern/engines/python ; python -m pip install .).
    Kalau engine tidak ada, semua metode memberi pesan yang jelas dan program tetap jalan."""

    def __init__(self, folder=None):
        self.eng = None
        self.folder = folder or os.path.join(os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__)), "matlab")

    def connect(self, shared_name=None):
        if not matlab_engine_available():
            return False, ("Paket 'matlab.engine' belum terpasang. Pasang dengan: pip install matlabengine "
                           "(versi harus sama dengan MATLAB Anda). Alternatif: tombol 'Ekspor' lalu jalankan wf_main.m.")
        import matlab.engine as me
        try:
            names = me.find_matlab()
            if shared_name and shared_name in names:
                self.eng = me.connect_matlab(shared_name)
                how = "tersambung ke sesi MATLAB '%s'" % shared_name
            elif names:
                self.eng = me.connect_matlab(names[0])
                how = "tersambung ke sesi MATLAB '%s' (matlab.engine.shareEngine)" % names[0]
            else:
                self.eng = me.start_matlab()
                how = "MATLAB baru dijalankan"
            self.eng.addpath(self.folder, nargout=0)
            return True, how
        except Exception as e:  # noqa
            self.eng = None
            return False, "Gagal menyambung MATLAB: %s" % e

    def _put(self, name, arr):
        import matlab
        self.eng.workspace[name] = matlab.double([float(v) for v in np.asarray(arr).ravel()], size=(len(np.asarray(arr).ravel()), 1))

    def run_pipeline(self, t, sp, uc, y, Ts, params, motor=None):
        """kirim data eksperimen ke MATLAB, jalankan wf_matlab_pipeline.m, kembalikan dict hasil."""
        if self.eng is None:
            raise RuntimeError("MATLAB belum tersambung")
        self._put("wf_t", t); self._put("wf_sp", sp); self._put("wf_uc", uc); self._put("wf_y", y)
        self.eng.workspace["wf_Ts"] = float(Ts)
        self.eng.workspace["wf_params_json"] = json.dumps(_jsonable(params))
        if motor is not None:
            self._put("wf_mt", motor["t"]); self._put("wf_mu", motor["u"]); self._put("wf_mw", motor["w"])
            self.eng.workspace["wf_mh"] = float(motor["h"])
            self.eng.workspace["wf_mts"] = float(motor.get("t_static", 21.0))
            self.eng.eval("wf_res = wf_matlab_pipeline(wf_t, wf_sp, wf_uc, wf_y, wf_Ts, wf_params_json, "
                          "wf_mt, wf_mu, wf_mw, wf_mh, wf_mts);", nargout=0)
        else:
            self.eng.eval("wf_res = wf_matlab_pipeline(wf_t, wf_sp, wf_uc, wf_y, wf_Ts, wf_params_json);", nargout=0)
        js = self.eng.eval("jsonencode(wf_res)", nargout=1)
        return json.loads(js)


def export_exchange(folder, lat=None, motor=None, params=None):
    """tulis berkas pertukaran untuk MATLAB (wf_main.m membacanya):
    wf_lateral.csv (t,sp,uc,y), wf_motor.csv (t,u,w), wf_params.json  (+ wf_exchange.mat bila scipy tersedia)."""
    os.makedirs(folder, exist_ok=True)
    out = {}
    if lat is not None:
        A = np.vstack([np.asarray(lat[k], float) for k in ("t", "sp", "uc", "y")]).T
        np.savetxt(os.path.join(folder, "wf_lateral.csv"), A, delimiter=",", header="t,sp,uc,y", comments="", fmt="%.6g")
        out["lateral"] = os.path.join(folder, "wf_lateral.csv")
    if motor is not None:
        A = np.vstack([np.asarray(motor[k], float) for k in ("t", "u", "w")]).T
        np.savetxt(os.path.join(folder, "wf_motor.csv"), A, delimiter=",", header="t,u,w", comments="", fmt="%.6g")
        out["motor"] = os.path.join(folder, "wf_motor.csv")
    pj = _jsonable(dict(params=params or {}, Ts=(params or {}).get("Ts", TS), motor_h=(motor or {}).get("h", 0.02),
                        motor_t_static=(motor or {}).get("t_static", 21.0),
                        power_profiles=POWER, power_active=POWER.get((params or {}).get("power"), POWER[POWER_A]),
                        K6=K6, R_WHEEL=R_WHEEL, TRACK=TRACK, report=report_model()))
    with open(os.path.join(folder, "wf_params.json"), "w", encoding="utf-8") as f:
        json.dump(pj, f, indent=1)
    out["params"] = os.path.join(folder, "wf_params.json")
    try:
        from scipy.io import savemat
        d = {}
        if lat is not None:
            d.update({"lat_" + k: np.asarray(lat[k], float) for k in ("t", "sp", "uc", "y")})
        if motor is not None:
            d.update({"mot_" + k: np.asarray(motor[k], float) for k in ("t", "u", "w")})
        d["params_json"] = json.dumps(pj)
        savemat(os.path.join(folder, "wf_exchange.mat"), d)
        out["mat"] = os.path.join(folder, "wf_exchange.mat")
    except Exception:  # noqa
        pass
    return out


def read_matlab_result(path):
    """baca wf_result.json yang ditulis wf_main.m / wf_matlab_pipeline.m."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# PENGUJIAN MANDIRI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    P = default_params()
    print("v0 = %.3f m/s  (base %.3f)" % (v0_of_base(P["base"]), P["base"]))
    t0 = time.time()
    m = identify_motor(P)
    print("MOTOR  a=%.2f (benar %.2f)  b=%.2f (benar %.2f)  tau=%.3f (benar %.3f)  fit=%.1f%%  K/V=%.2f (laporan %.2f)" % (
        m["a"], m["truth"]["a"], m["b"], m["truth"]["b"], m["tau"], m["truth"]["tau"], m["fit"], m["K_per_V"], m["K_per_V_report"]))
    print("  %.1f s" % (time.time() - t0))
