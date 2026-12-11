"""wallflower - satu aplikasi, dua tab: Simulasi 3D dan Kontrol Robot (ESP32).

Jalankan:  klik dua kali "Jalankan GUI.bat"   (atau  py wallfollower_app.py )

Tab Simulasi 3D  : simulator lengkap (PID, setpoint, identifikasi, MATLAB) dari wallfollower_sim_rev12.py.
Tab Kontrol Robot: sambung ke ESP32 lewat WiFi "WallFollower", jalankan robot, lihat sensor, rekam CSV.
"""
import os
import sys
import traceback
import tkinter as tk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gui_esp32 as G   # noqa: E402  (tema & tab kontrol robot)

APP_DIR = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))


def _matplotlib_tk():
    import matplotlib
    try:
        matplotlib.use("TkAgg", force=True)
    except Exception:
        pass


def build_sim_tab(parent, state):
    _matplotlib_tk()
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    import matplotlib.pyplot as plt
    import wallfollower_sim_rev12 as sim_mod

    fig = Figure(figsize=(13.2, 7.1))
    canvas = FigureCanvasTkAgg(fig, master=parent)
    widget = canvas.get_tk_widget()
    widget.configure(bg=G.BG, highlightthickness=0)
    widget.pack(fill="both", expand=True)

    orig = plt.figure
    plt.figure = lambda *a, **k: fig
    try:
        sim_mod.build_app()
    finally:
        plt.figure = orig

    canvas.draw()
    state["sim_canvas"] = canvas
    state["sim_fig"] = fig
    return canvas


class TabBar(tk.Frame):
    """tab bergaya segmented control di header."""

    def __init__(self, parent, items, on_select):
        super().__init__(parent, bg=G.LINE, padx=1, pady=1)
        self.btns = {}
        self.on_select = on_select
        for i, (key, text) in enumerate(items):
            b = G.FlatButton(self, text, lambda k=key: self.select(k), "ghost", padx=20, pady=7)
            b.grid(row=0, column=i, padx=(0, 1) if i < len(items) - 1 else 0)
            self.btns[key] = b

    def select(self, key):
        for k, b in self.btns.items():
            b.set_kind("selected" if k == key else "ghost")
        self.on_select(key)


def launch():
    root = tk.Tk()
    root.title("wallflower - Simulasi & Kontrol Robot")
    root.configure(bg=G.BG)
    root.geometry("1360x840")
    root.minsize(1180, 720)
    try:
        root.state("zoomed")
    except tk.TclError:
        pass
    G.setup_styles(root)

    # ---- header
    header = tk.Frame(root, bg=G.SURFACE, highlightthickness=1, highlightbackground=G.LINE)
    header.pack(fill="x")
    inner = tk.Frame(header, bg=G.SURFACE)
    inner.pack(fill="x", padx=18, pady=10)
    brand = tk.Frame(inner, bg=G.SURFACE)
    brand.pack(side="left")
    tk.Label(brand, text="wallflower", font=("Segoe UI Semibold", 15), bg=G.SURFACE, fg=G.INK).pack(side="left")
    tk.Label(brand, text="simulasi & kontrol robot ESP32", font=G.UI, bg=G.SURFACE, fg=G.MUTED).pack(
        side="left", padx=(10, 0), pady=(4, 0))

    body = tk.Frame(root, bg=G.BG)
    body.pack(fill="both", expand=True)
    body.rowconfigure(0, weight=1)
    body.columnconfigure(0, weight=1)
    sim_tab = tk.Frame(body, bg=G.BG)
    esp_tab = tk.Frame(body, bg=G.BG)
    for f in (sim_tab, esp_tab):
        f.grid(row=0, column=0, sticky="nsew")

    state = {}

    def anim(run):
        a = getattr(state.get("sim_fig"), "_anim", None)
        if a is None:
            return
        try:
            (a.event_source.start if run else a.event_source.stop)()
        except Exception:
            pass

    def on_tab(key):
        (esp_tab if key == "esp" else sim_tab).tkraise()
        anim(key == "sim")                         # simulasi dijeda saat tab kontrol dibuka (hemat CPU)

    tabs = TabBar(inner, [("esp", "Kontrol Robot"), ("sim", "Simulasi 3D")], on_tab)
    tabs.pack(side="right")

    esp_app = G.App(esp_tab, window=root)
    build_sim_tab(sim_tab, state)
    tabs.select("esp")

    def on_close():
        esp_app.shutdown()
        anim(False)
        try:
            import matplotlib.pyplot as plt
            plt.close("all")
        except Exception:
            pass
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()


def main():
    """jalankan aplikasi; bila gagal, tampilkan pesan (pythonw / .exe tidak punya konsol) dan simpan log."""
    try:
        launch()
    except Exception:
        msg = traceback.format_exc()
        log = os.path.join(APP_DIR, "wallfollower_error.log")
        try:
            with open(log, "w", encoding="utf-8") as f:
                f.write(msg)
        except OSError:
            log = "(log tidak bisa ditulis)"
        try:
            from tkinter import messagebox
            r = tk.Tk()
            r.withdraw()
            messagebox.showerror("wallflower gagal dibuka",
                                 "Terjadi kesalahan saat membuka aplikasi.\n\n%s\n\nDetail lengkap: %s"
                                 % (msg.strip().splitlines()[-1], log))
            r.destroy()
        except Exception:
            print(msg, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
