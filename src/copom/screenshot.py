"""Tira o print do painel (site/_site/index.html) para o README, com Chrome headless.

Se não houver Chrome/Chromium instalado, apenas avisa: o print antigo é mantido e o
pipeline não falha por isso.

Uso: python -m copom.screenshot
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from copom.config import FIGURES, ROOT

PAGE = ROOT / "site" / "_site" / "index.html"
OUT = FIGURES / "painel.png"
CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
]


def find_chrome() -> str | None:
    for c in CANDIDATES:
        path = c if Path(c).exists() else shutil.which(c)
        if path:
            return path
    return None


def main(width: int = 1100, height: int = 1245) -> None:
    chrome = find_chrome()
    if not chrome or not PAGE.exists():
        print("Print do painel não atualizado (Chrome ou painel renderizado ausente).")
        return
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--hide-scrollbars",
        f"--window-size={width},{height}",
        f"--screenshot={OUT}",
        PAGE.as_uri(),
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=120)
    print(f"Print do painel: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
