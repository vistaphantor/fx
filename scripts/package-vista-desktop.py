"""Build a source-based Windows installer ZIP containing only application code."""
from __future__ import annotations

import argparse
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent.parent
FILES = (
    "Install VistaAI FX.cmd", "Install Local Model Runtime.cmd",
    "vista_desktop.py", "README.md", "docs/VISTA_DESKTOP.md",
    "docs/VISTAAI_FX_ARCHITECTURE_AUDIT.md", "scripts/install-vista-desktop.ps1",
    "src/__init__.py", "src/config.py", "src/market_data.py", "src/tradingview.py",
)
MODULE_DIRS = ("src/desktop", "src/language", "src/strategy")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    out.parent.mkdir(parents=True, exist_ok=True)
    paths = {ROOT / name for name in FILES}
    for package in MODULE_DIRS:
        paths.update(p for p in (ROOT / package).rglob("*.py") if p.is_file() and not p.is_symlink())
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for src in sorted(paths):
            if not src.is_file() or src.is_symlink():
                raise ValueError(f"Missing application file: {src.name}")
            name = src.relative_to(ROOT).as_posix()
            data = src.read_bytes()
            if name.endswith((".cmd", ".ps1")):
                data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
                if name.endswith(".ps1"):
                    data = b"\xef\xbb\xbf" + data  # Windows PowerShell 5 reads UTF-8 with a BOM.
            archive.writestr("VistaAI FX Workbench/" + name, data)
    with zipfile.ZipFile(out) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"Damaged archive entry: {bad}")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
