#!/usr/bin/env python3
"""Convert a Markdown file to HTML next to itself.

MathJax is loaded from CDN, so $...$ and $$...$$ render in the browser.
Relative image links keep working because the .html is written in the same
directory as the .md file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mistune
from mistune.plugins.math import math

HEAD = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body {{ max-width: 42rem; margin: 2rem auto; padding: 0 1rem;
       font: 16px/1.6 system-ui, -apple-system, sans-serif; }}
img {{ max-width: 100%; }}
pre {{ overflow-x: auto; }}
</style>
<script id="MathJax-script" async
  src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
</head>
<body>
"""
TAIL = "\n</body>\n</html>\n"


def convert(src: Path) -> Path:
    src = src.expanduser().resolve()
    if not src.is_file():
        raise SystemExit(f"not a file: {src}")

    body = mistune.create_markdown(plugins=[math])(src.read_text(encoding="utf-8"))
    html = HEAD.format(title=src.stem) + body + TAIL

    dst = src.with_suffix(".html")
    dst.write_text(html, encoding="utf-8")
    return dst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="Markdown file to convert")
    args = parser.parse_args()

    print(convert(args.file))


if __name__ == "__main__":
    main()
