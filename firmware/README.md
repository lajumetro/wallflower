# wallflower firmware (ESP32)

Sketch: `wall_follower_esp32_ap/wall_follower_esp32_ap.ino`

## 1. Set the pins

Open the sketch and edit the **PIN** section at the top. Default wiring:

| Component | L298N / sensor pin | ESP32 GPIO |
|---|---|---|
| Left motor | ENA (PWM) | 25 |
| | IN1 / IN2 | 26 / 27 |
| Right motor | ENB (PWM) | 13 |
| | IN3 / IN4 | 32 / 33 |
| HC-SR04 front | TRIG / ECHO | 5 / 34 |
| HC-SR04 left | TRIG / ECHO | 18 / 35 |
| HC-SR04 right | TRIG / ECHO | 19 / 39 |
| Status LED | - | 2 (board default) |

Wiring notes:

- **HC-SR04 ECHO outputs 5 V.** Add a voltage divider (for example 1 kΩ in series and 2 kΩ to GND) before the ESP32 pin.
- Remove the ENA/ENB jumpers on the L298N so PWM can control the speed.
- Connect the ESP32, L298N, and battery grounds together.
- Avoid GPIO 0, 2 (as inputs), 6-11, 12, and 15. These pins are used during boot or flashing.
- If one wheel spins backward, set `BALIK_MOTOR_KIRI` or `BALIK_MOTOR_KANAN` to `true`.

## 2. Upload

1. Arduino IDE, Board Manager: install **esp32 by Espressif** (version 2.x or 3.x).
2. Tools, Board: **ESP32 Dev Module**, then select the COM port.
3. Upload. Open Serial Monitor at 115200: `WiFi "WallFollower" active, IP 192.168.4.1 port 8080`.
4. Connect to the **WallFollower** WiFi and open the GUI, **Robot Control** tab, then **Connect**.

Commands can also be typed in Serial Monitor: `SP=15`, `RUN=1`, `STOP`, `GET`, `SAVE`.

The robot stops automatically when the GUI disconnects. `SAVE` keeps SP, PID, BASE, and WALL after the ESP32 is powered off.

## First safe test

1. Lift the robot so the wheels do not touch the floor, then connect the GUI.
2. Check all three sensor readings by moving a hand in front of each sensor.
3. Send `RUN=1`. Both wheels must spin **forward**. If not, change `BALIK_MOTOR_...`.
4. Place the robot on the floor next to a wall only after the wheel direction is correct.
