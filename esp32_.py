"""Klien WiFi untuk wall_follower_esp32_ap.ino

Pakai:
    1. Sambungkan WiFi komputer ke "WallFollower" (password 12345678)
    2. py esp32_.py
Ketik perintah di terminal (mis. SP=18, KP=0.06, WALL=R, RUN=0, GET), Enter untuk kirim.
Data direkam ke data_robot_YYYYmmdd_HHMMSS.csv (satu berkas baru per sesi, sama seperti gui_esp32.py) dengan kolom:
t_ms,depan_cm,kiri_cm,kanan_cm,d_filt_cm,sp_cm,uc,uL,uR,mode
(d_filt_cm = y, sp_cm = sp, uc = keluaran PID -> cocok untuk identifikasi di MATLAB/GUI).
"""
import datetime
import os
import socket
import sys
import threading

HOST, PORT = "192.168.4.1", 8080
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "data_robot_%s.csv" % datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))

s = socket.create_connection((HOST, PORT), timeout=10)
s.settimeout(None)
print(f"Terhubung ke {HOST}:{PORT}. Ketik perintah lalu Enter (Ctrl+C untuk keluar).")
print(f"Data direkam ke {OUT}")


def kirim():
    for line in sys.stdin:
        s.sendall((line.strip() + "\n").encode())


threading.Thread(target=kirim, daemon=True).start()

with open(OUT, "w", newline="") as f:
    f.write("t_ms,depan_cm,kiri_cm,kanan_cm,d_filt_cm,sp_cm,uc,uL,uR,mode\n")
    buf = ""
    try:
        while True:
            data = s.recv(4096)
            if not data:
                print("Koneksi ditutup oleh ESP32.")
                break
            buf += data.decode(errors="ignore")
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if line[0].isdigit() and line.count(",") == 9:
                    f.write(line + "\n")
                    f.flush()
                    print(line)
                else:
                    print(">>", line)          # balasan perintah (OK/ERR)
    except KeyboardInterrupt:
        s.sendall(b"STOP\n")                   # robot berhenti saat klien keluar
        print("\nSTOP dikirim.")