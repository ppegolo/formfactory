"""Full-page screenshots of pages of the built documentation, in headless Chromium.

    python tools/screens.py BUILD_DIR OUT_DIR [PAGE ...] [--width 1280] [--dark]

``BUILD_DIR`` is the HTML output of ``sphinx-build``, ``PAGE`` a path inside it without the
``.html`` suffix (``index``, ``guides/shelxle``; by default ``index``). One PNG per page lands in
``OUT_DIR``, named after the page with ``/`` replaced by ``-``. Playwright is a development tool
and not a dependency of the package: ``pip install playwright``, and set
``PLAYWRIGHT_BROWSERS_PATH`` when the browsers were installed somewhere else.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def screenshot(build: Path, out: Path, pages: list[str], width: int, dark: bool) -> list[Path]:
    """Screenshot each page of a built site.

    Args:
        build: The HTML output directory.
        out: Where the PNG files are written (created if missing).
        pages: Page paths inside ``build``, without the ``.html`` suffix.
        width: Viewport width in pixels.
        dark: Render with the dark colour scheme.

    Returns:
        The written files, in the order of ``pages``.
    """
    from playwright.sync_api import sync_playwright

    out.mkdir(parents=True, exist_ok=True)
    written = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(
            viewport={"width": width, "height": 900},
            color_scheme="dark" if dark else "light",
        )
        for name in pages:
            page.goto((build / f"{name}.html").resolve().as_uri())
            page.wait_for_load_state("networkidle")
            # Mermaid diagrams are drawn by a script after the load
            page.wait_for_timeout(1500)
            path = out / (name.replace("/", "-") + ".png")
            page.screenshot(path=str(path), full_page=True)
            written.append(path)
        browser.close()
    return written


def main() -> None:
    """Parse the command line and write the screenshots."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("build", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("pages", nargs="*", default=["index"])
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--dark", action="store_true")
    args = parser.parse_args()
    for path in screenshot(args.build, args.out, args.pages, args.width, args.dark):
        print(path)


if __name__ == "__main__":
    main()
