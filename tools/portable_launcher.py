"""Dependency-free launcher and diagnostics for the Windows portable bundle."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


TARGET_WINDOW = "Toontown: Anywhere"
TARGET_CLIENT = "Toontown: Anywhere v1.3.2+ (Windows Electron release)"


def executable_dir() -> Path:
    return Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]


def runtime_root() -> Path:
    """PyInstaller 6 stores package data under _internal by default."""
    base = executable_dir()
    internal = base / "_internal"
    return internal if internal.is_dir() else base


def check_runtime() -> list[str]:
    problems: list[str] = []
    if sys.platform != "win32":
        problems.append("This portable release requires 64-bit Windows 10/11.")
    if sys.maxsize <= 2**32:
        problems.append("A 64-bit runtime is required.")
    root = runtime_root()
    required = (
        "assets/models/nametag_yolo26n_ttc.onnx",
        "data/graphs.json",
        "data/building_names.json",
        "data/world",
    )
    for rel in required:
        if not (root / rel).exists():
            problems.append(f"Missing bundled resource: {rel}")
    world_dir = root / "data/world"
    if world_dir.is_dir() and not any(world_dir.glob("*.json")):
        problems.append("No extracted world graphs were bundled under data/world.")
    cuda_provider = list(root.rglob("onnxruntime_providers_cuda.dll")) if root.exists() else []
    if not cuda_provider:
        problems.append("The CUDA execution provider DLL is not present in the bundle. Rebuild with the NVIDIA profile.")
    return problems


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Toontown AutoTask portable launcher")
    parser.add_argument("--check", action="store_true", help="run diagnostics only")
    parser.add_argument("bot_args", nargs=argparse.REMAINDER, help="arguments passed to navigate_mission.exe (put them after --)")
    args = parser.parse_args()
    problems = check_runtime()
    print(f"Target client: {TARGET_CLIENT}")
    print(f"Expected game window: {TARGET_WINDOW}")
    if problems:
        print("PORTABLE RELEASE CHECK")
        for item in problems:
            print(f"[!] {item}")
        if args.check:
            return 2
    else:
        print("[OK] Bundled models, navigation data and NVIDIA provider DLL are present.")
    if args.check:
        return 0

    base = executable_dir()
    driver = base / "navigate_mission.exe"
    if not driver.exists():
        print(f"[ERROR] Mission entry point not found: {driver}")
        return 2
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")

    # Toontown: Anywhere is an Electron/Chromium wrapper around the WebAssembly
    # client, not the native Panda3D HWND used by the bot's posted-input backend.
    # Capture its exact top-level title with WGC and send input through the
    # foreground desktop backend. User-supplied flags come last and can override
    # either default when explicitly testing an alternate backend/window.
    command = [
        str(driver),
        "--window", TARGET_WINDOW,
        "--capture-backend", "browser",
        "--input-backend", "browser",
        "--cdp-url", "http://127.0.0.1:9222",
        *args.bot_args,
    ]
    print("Launching AutoTask for Toontown: Anywhere.")
    print("Open Toontown: Anywhere in the dedicated CDP browser profile before starting AutoTask.")
    print("Press Escape in the game or Ctrl+C here to stop safely.")
    try:
        return subprocess.call(command, cwd=str(runtime_root()), env=env)
    except KeyboardInterrupt:
        print("\\nStop requested.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
