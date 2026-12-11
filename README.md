# wallflower

*Too shy for the dance floor. Perfect for the walls.*

Robot wall follower ESP32: aplikasi desktop (kontrol robot lewat WiFi + simulasi 3D) dan firmware.

## Isi

| Berkas | Fungsi |
|---|---|
| `Jalankan GUI.bat` | Buka aplikasi (klik dua kali). Mengecek Python dan memasang numpy/matplotlib bila belum ada. |
| `wallfollower_app.py` | Aplikasi utama: tab **Kontrol Robot** dan **Simulasi 3D** |
| `gui_esp32.py` | Tab Kontrol Robot: sambung ke ESP32, atur setpoint/PID, jalankan, grafik, rekam CSV |
| `wallfollower_sim_rev12.py` | Simulator 3D: PID, Ziegler-Nichols, setpoint dinamis, identifikasi sistem |
| `wf_core.py` | Inti simulasi tanpa GUI (fisika robot + logika firmware), hanya butuh numpy |
| `robot_mesh.npz` | Model 3D robot dari CAD |
| `esp32_.py` | Klien terminal sederhana (alternatif GUI) |
| `firmware/` | Firmware ESP32 (Arduino). Atur pin di bagian atas sketch, lihat `firmware/README.md` |
| `matlab/` | Opsional: identifikasi & tuning PID di MATLAB/Simulink |

## Pakai

1. Upload firmware ke ESP32 (lihat `firmware/README.md`).
2. Nyalakan robot, sambungkan WiFi laptop ke **WallFollower** (sandi `12345678`).
3. Klik dua kali `Jalankan GUI.bat` → **Sambungkan** → **Terapkan ke robot** → **Jalankan**.
   **STOP DARURAT** atau tombol Esc menghentikan robot.

Butuh Python 3.10+ dengan numpy dan matplotlib.

## Protokol

TCP `192.168.4.1:8080`, teks per baris.

- Perintah: `SP=15`, `KP=0.0514`, `KI=0.0083`, `KD=0.005`, `BASE=0.12`, `WALL=L|R`, `RUN=0|1`, `STOP`, `GET`, `SAVE`
- Data dari robot tiap 60 ms: `t_ms,depan_cm,kiri_cm,kanan_cm,d_filt_cm,sp_cm,uc,uL,uR,mode`
  (mode 0 = ikuti dinding, 1 = belok, 2 = cari dinding, 3 = berhenti)

## Uji cepat

```
py gui_esp32.py --selftest     # parser + komunikasi socket
py wf_core.py                  # simulasi + identifikasi motor
```
