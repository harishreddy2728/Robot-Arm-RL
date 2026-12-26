"""Launch the 3D Realistic Ultra-HD Robotics Studio Dashboard.

Example
-------
python dashboard.py --port 8050
python dashboard.py --port 8050 --no-browser
"""
from __future__ import annotations

import argparse
import threading
import webbrowser
from pathlib import Path

from robot_arm_rl.dashboard_server import create_server


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Launch the 3D Ultra-HD Fetch Robot Arm RL Dashboard.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8050)
    p.add_argument("--project-root", default=".")
    p.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    server = create_server(host=args.host, port=args.port, project_root=Path(args.project_root))
    url = f"http://{args.host}:{args.port}/"
    print(f"3D Ultra-HD Robotics Dashboard running at {url}")
    print("Press Ctrl+C to stop.")

    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
