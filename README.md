# wallflower

Wall-following robot for the ESP32: firmware, a desktop control GUI, and a 3D simulator with PID tuning and system identification.

| Robot Control | 3D Simulation |
|---|---|
| ![Robot Control tab](docs/preview-control.png) | ![3D Simulation tab](docs/preview-simulation.png) |

## What is included

- **Firmware** for an ESP32 with three HC-SR04 sensors, an L298N driver, and a WiFi access point.
- **Robot Control tab**: live sensor readings, setpoint and PID controls, a response chart, CSV recording, a live CAD preview with wheel direction, and an emergency stop.
- **3D Simulation tab**: a full robot model with PID, Ziegler-Nichols tuning, dynamic setpoints, motor and lateral system identification, and optional MATLAB integration.
- **MATLAB/Simulink folder** for offline identification and tuning.

## Requirements

- Python 3.10 or newer with `numpy` and `matplotlib`.
- Windows for the GUI launcher. The Python modules also run on other systems with Tk.
- MATLAB is optional and only needed for the `matlab/` workflow.

## Quick start

1. Upload the firmware to the ESP32. See `firmware/README.md`.
2. Power on the robot and connect the computer to the **WallFollower** WiFi network.
3. Open the GUI by double-clicking `Run GUI.bat`, or run:

   ```
   py wallfollower_app.py
   ```

4. In the **Robot Control** tab, click **Connect**, then **Apply to robot**, then **Run**.
5. Click **EMERGENCY STOP** or press Esc to stop the robot.

## Files

| File | Purpose |
|---|---|
| `Run GUI.bat` | Launcher. Checks Python and installs numpy/matplotlib if missing. |
| `wallfollower_app.py` | Main app with the **Robot Control** and **3D Simulation** tabs. |
| `gui_esp32.py` | Robot Control tab: WiFi link, setpoint and PID controls, chart, CSV recording, CAD preview. |
| `wallfollower_sim_rev12.py` | 3D simulator: PID, Ziegler-Nichols, dynamic setpoints, identification. |
| `wf_core.py` | Simulation core without GUI: robot physics and firmware logic. Needs only numpy. |
| `robot_mesh.npz` | 3D robot mesh generated from the CAD assembly. |
| `esp32_.py` | Minimal terminal client as an alternative to the GUI. |
| `firmware/` | ESP32 firmware for Arduino. See `firmware/README.md`. |
| `matlab/` | Optional MATLAB/Simulink identification and tuning workflow. |

## Protocol

TCP at `192.168.4.1:8080`, one text command per line.

- Commands: `SP=15`, `KP=0.0514`, `KI=0.0083`, `KD=0.005`, `BASE=0.12`, `WALL=L|R`, `RUN=0|1`, `STOP`, `GET`, `SAVE`
- Telemetry every 60 ms: `t_ms,depan_cm,kiri_cm,kanan_cm,d_filt_cm,sp_cm,uc,uL,uR,mode`
- Mode values: `0` follow wall, `1` turn, `2` find wall, `3` stop

## Self-tests

```
py gui_esp32.py --selftest     # parser and socket communication
py wf_core.py                  # simulation and motor identification
```

## MATLAB workflow

See `matlab/README.md` for file mode, MATLAB Engine mode, and the Simulink models.
