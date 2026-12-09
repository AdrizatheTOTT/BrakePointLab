"""Brake Point Lab 2 - start the application.

    python app.py                 open the workbench (own window if Edge/Chrome is found, else a browser tab)
    python app.py --no-window     start without opening anything (then visit the printed address)
    python app.py --selftest      30-second headless check of physics, autopilot, renderer and API

Everything runs on this computer only (127.0.0.1). MuJoCo steps the physics at 1 kHz in this process.
"""
from __future__ import annotations
import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser


def open_window(url: str) -> str:
    """Open the UI in a chrome-less app window if a Chromium browser exists, otherwise in the default browser."""
    cands = []
    if sys.platform.startswith("win"):
        for base in (os.environ.get("PROGRAMFILES(X86)"), os.environ.get("PROGRAMFILES"), os.environ.get("LOCALAPPDATA")):
            if base:
                cands += [os.path.join(base, "Microsoft", "Edge", "Application", "msedge.exe"),
                          os.path.join(base, "Google", "Chrome", "Application", "chrome.exe")]
    elif sys.platform == "darwin":
        cands += ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                  "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"]
    else:
        for n in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"):
            p = shutil.which(n)
            if p:
                cands.append(p)
    for exe in cands:
        if exe and os.path.exists(exe):
            try:
                subprocess.Popen([exe, f"--app={url}", "--window-size=1500,900"],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return "window"
            except OSError:
                continue
    webbrowser.open(url)
    return "browser"


def selftest() -> int:
    import json
    import urllib.request
    import numpy as np
    from bpl.server import App, serve
    from bpl.autopilot import run_lap
    ok = True

    def check(name, cond, info=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}")

    print("Brake Point Lab self-test")
    app = App(render=True, width=640, height=360)
    S = app.sim
    check("model loads", S.m.nv == 16, f"(nq={S.m.nq}, nv={S.m.nv}, mass={S.mass:.0f} kg)")
    S.reset(station=0)
    for _ in range(400):
        S.ctrl.update(throttle=0, brake=0, steer=0)
        S.step()
    check("car rests on four tyres", abs(sum(S.fz) - S.mass * 9.81) < 0.03 * S.mass * 9.81, f"(sum Fz={sum(S.fz):.0f} N)")
    r = run_lap(S, laps=1)
    check("autopilot completes a valid lap", r["lap_time"] and r["valid"] and not r["crashed"],
          f"(MuJoCo {r['lap_time']:.2f} s, plan {r['predicted']:.2f} s)")
    check("plan and MuJoCo agree within 4 %", abs(r["lap_time"] - r["predicted"]) / r["predicted"] < 0.04)
    try:
        app._init_renderer()
        app._render()
        check("offscreen renderer", app.frame is not None and len(app.frame) > 5000, f"({len(app.frame)} byte JPEG)")
    except Exception as e:
        check("offscreen renderer", False, f"({e})")
    srv, port = serve(app, 8790)
    st = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/static", timeout=10).read())
    check("API /api/static", st["track"]["n"] == S.track.n)
    html = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=10).read()
    check("interface is served", b"Brake Point Lab" in html, f"({len(html)} bytes)")
    srv.shutdown()
    try:
        app.renderer.close()
    except Exception:
        pass
    print("RESULT:", "all checks passed" if ok else "something failed - send this output")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description="Brake Point Lab 2")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--size", default="960x540", help="render size, e.g. 1280x720")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--shadows", action="store_true", help="start with real shadow maps on (also a button in the app)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    from bpl.server import App, serve
    w, h = (int(x) for x in a.size.lower().split("x"))
    print("Building the model and planning the lap ...")
    app = App(width=w, height=h, fps=a.fps, shadows=a.shadows)
    srv, port = serve(app, a.port)
    url = f"http://127.0.0.1:{port}/"
    app.start_reference()
    print(f"Brake Point Lab is running at {url}   (close this console window to quit)")
    if not a.no_window:
        threading.Timer(0.8, lambda: print("Opened in:", open_window(url))).start()
    try:
        app.run()
    except KeyboardInterrupt:
        pass
    finally:
        app.running = False
        srv.shutdown()


if __name__ == "__main__":
    main()
