# Firmware wallflower (ESP32)

Sketch: `wall_follower_esp32_ap/wall_follower_esp32_ap.ino`

## 1. Sesuaikan pin
Buka sketch, bagian **PIN - UBAH SESUAI WIRING ROBOT KAMU** (paling atas). Default:

| Komponen | Pin L298N / sensor | GPIO ESP32 |
|---|---|---|
| Motor kiri | ENA (PWM) | 25 |
| | IN1 / IN2 | 26 / 27 |
| Motor kanan | ENB (PWM) | 13 |
| | IN3 / IN4 | 32 / 33 |
| HC-SR04 depan | TRIG / ECHO | 5 / 34 |
| HC-SR04 kiri | TRIG / ECHO | 18 / 35 |
| HC-SR04 kanan | TRIG / ECHO | 19 / 39 |
| LED status | – | 2 (bawaan board) |

Catatan wiring:
- **ECHO HC-SR04 keluar 5 V.** Pasang pembagi tegangan (mis. 1 kΩ seri + 2 kΩ ke GND) sebelum masuk ESP32.
- Lepas jumper ENA/ENB di L298N supaya kecepatan bisa diatur PWM.
- GND ESP32, L298N, dan baterai harus disambung jadi satu.
- Hindari GPIO 0, 2 (untuk input), 6–11, 12, 15 karena dipakai saat boot / flash.
- Kalau satu roda berputar terbalik, ubah `BALIK_MOTOR_KIRI` / `BALIK_MOTOR_KANAN` jadi `true`.

## 2. Upload
1. Arduino IDE → Board Manager → pasang **esp32 by Espressif** (versi 2.x atau 3.x).
2. Tools → Board → **ESP32 Dev Module**, pilih port COM.
3. Upload. Buka Serial Monitor 115200: muncul `WiFi "WallFollower" aktif, IP 192.168.4.1 port 8080`.

## 3. Pakai
Sambungkan laptop ke WiFi **WallFollower** (password `12345678`), buka aplikasi GUI → tab Kontrol Robot → Sambungkan.
Perintah juga bisa diketik di Serial Monitor (mis. `SP=15`, `RUN=1`, `STOP`, `GET`, `SAVE`).

Robot otomatis berhenti bila GUI terputus. `SAVE` menyimpan SP/PID/BASE/WALL agar tetap ada setelah ESP32 dimatikan.

## Uji pertama yang aman
1. Angkat robot (roda tidak menyentuh lantai), sambungkan GUI.
2. Cek pembacaan tiga sensor dengan menaruh tangan di depan tiap sensor.
3. `RUN=1` → kedua roda harus berputar **maju**. Kalau tidak, ubah `BALIK_MOTOR_...`.
4. Baru turunkan ke lantai di samping dinding.
