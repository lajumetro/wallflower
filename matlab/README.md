# wallflower — sisi MATLAB / Simulink

Folder ini pasangan `wf_core.py` + `wallfollower_sim_rev12.py` dan harus berada di subfolder `matlab/` di samping kedua berkas itu
(skrip MATLAB membaca `..\matlab_exchange\`).

## Cara pakai
1. **Mode berkas (paling mudah)** — di program Python tekan *Panel Setpoint / Identifikasi / MATLAB* → **Ekspor data**.
   Di MATLAB: `cd` ke folder `matlab`, jalankan `wf_main`. Hasil ditulis ke `matlab_exchange/wf_result.json`;
   di Python tekan **Muat wf_result.json** lalu **Terapkan PID dari MATLAB & uji step**.
2. **MATLAB Engine** — `pip install matlabengine` (versi sama dengan MATLAB), lalu tombol **Kirim & jalankan di MATLAB**
   memanggil `wf_matlab_pipeline.m` langsung.
3. **Mandiri (tanpa Python)** — `wf_main` tanpa berkas ekspor: data dibangkitkan dari model Simulink `wf_physical` dan `wf_motor_experiment`.
4. **MATLAB → Python** — `out = wf_py_call('tune')`, `wf_py_call('zn')`, `wf_py_call('step','dref',5)` (butuh `pyenv`).

## Simulink
`wf_build_simulink` membangun (otomatis, tanpa menggambar manual) dua model:
* `wf_physical.slx` — robot lengkap: setpoint → EMA 0,5 → PID (anti-windup ±0,3, Kd pada pengukuran) → clamp → dead-zone duty L298N
  → motor orde-1 → kinematika diferensial → heading → jarak dinding → sensor (derau, ZOH 60 ms, batas 0–40 cm, sensor di depan as roda).
* `wf_lateral_id.slx` — loop sama, plant = model ARX hasil identifikasi (`wf_result.mat`). Bandingkan dengan `wf_physical`.

Variabel model dipasang oleh `wf_workspace` (Kp, Ki, Kd, base, wall, bias, tau, model ARX, setpoint PRBS/step).
Contoh: `ex = wf_sim_data('wf_physical', 60, struct('kp',0.08,'sp_kind','step','amp',3))`.

## Isi berkas
| Berkas | Fungsi |
|---|---|
| `wf_main.m` | alur lengkap + gambar + `wf_result.json` |
| `wf_matlab_pipeline.m` | titik masuk dari Python (matlab.engine) |
| `wf_id_motor.m` | a, b (statis), tau (ARX-IV orde-1); pembanding `tfest` bila ada toolbox |
| `wf_id_lateral.m`, `wf_arx_iv.m`, `wf_iv.m` | ARX(na,nb,nk) + IV data loop tertutup, pilih orde lewat validasi loop tertutup |
| `wf_cl_sim.m`, `wf_cl_cost.m`, `wf_tune_pid.m` | simulasi loop tertutup persis firmware, biaya ITAE+overshoot+kekokohan, tuning |
| `wf_build_simulink.m`, `wf_workspace.m`, `wf_sim_data.m` | model Simulink & penjalan percobaan |
| `wf_defaults.m`, `wf_duty.m`, `wf_motor_experiment.m`, `wf_toolboxes.m`, `wf_py_call.m`, `wf_fitpct.m` | pendukung |

Toolbox: alur dasar hanya butuh MATLAB (+ Simulink untuk model). System Identification dan Control System Toolbox opsional.
Catatan: model fisik Simulink menyederhanakan sensor bersudut menjadi jarak tegak lurus di titik sensor; hasil identifikasi
dari data Python dan dari `wf_physical` bisa sedikit berbeda.
