"""Where files live, both when run from source and when frozen into an .exe by PyInstaller."""
import os
import sys

if getattr(sys, "frozen", False):
    RES_DIR = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))       # bundled read-only files (ui/)
    DATA_DIR = os.path.join(os.path.dirname(sys.executable), "BrakePointLab_data")   # generated model + saved runs
else:
    RES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = RES_DIR

UI_DIR = os.path.join(RES_DIR, "ui")
MODEL_DIR = os.path.join(DATA_DIR, "model")
ASSET_DIR = os.path.join(MODEL_DIR, "assets")
CUSTOM_DIR = os.path.join(MODEL_DIR, "custom")
RUNS_DIR = os.path.join(DATA_DIR, "runs")
for _d in (MODEL_DIR, ASSET_DIR, CUSTOM_DIR, RUNS_DIR):
    os.makedirs(_d, exist_ok=True)
