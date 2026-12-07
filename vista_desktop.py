"""Double-clickable entry point; Python 3.11+ with the Tk component installed."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def user_data_dir() -> Path:
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "VistaAI-FX" / "data"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "vistaai-fx"


def main(argv: list[str] | None = None) -> int:
    options = argparse.ArgumentParser(description="VistaAI FX desktop: offline bot, local model and tool traces.")
    options.add_argument("--smoke", action="store_true", help="Open briefly to check Tk and application startup.")
    options.add_argument("--headless-smoke", action="store_true", help="Check controller wiring without Tk or PyTorch.")
    args = options.parse_args(argv)

    from src.desktop.controller import DesktopController
    controller = DesktopController(user_data_dir())
    if args.headless_smoke:
        phases = []
        result = controller.ask("/bot", tools=False, emit=phases.append)
        figure = controller.release_demo()
        figure_result = controller.ask("/figures", tools=False, emit=lambda event: None)
        if figure.value != "+0.4%" or not figure.example or "+0.7%" in figure_result:
            raise RuntimeError("The offline example did not select the as-of correction.")
        print(json.dumps({"release_evidence": figure_result, "integration": "ok", "bot": controller.run_demo()["status"],
                          "tool_phases": [p["phase"] for p in phases], "result": result}))
        return 0

    import tkinter as tk
    from src.desktop.ui import App
    root = tk.Tk()
    App(root, controller)
    if args.smoke:
        root.after(350, root.destroy)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
