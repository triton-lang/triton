#!/usr/bin/env python3
"""Generate a Simple Repository API (PEP 503) package index.

Reads wheel URLs from stdin, one per line, each optionally ending in a
`#sha256=<hash>` fragment, and writes `<output-dir>/index.html` plus one
`<output-dir>/<project>/index.html` per project:

    echo https://example.com/triton-3.9.0-cp311-cp311-linux_x86_64.whl | package-index.py out
"""

import argparse
import html
import re
import sys
from collections import defaultdict
from pathlib import Path
from urllib.parse import unquote, urlsplit

PAGE = """<!DOCTYPE html>
<html>
  <head>
    <meta name="pypi:repository-version" content="1.0">
    <title>{title}</title>
  </head>
  <body>
{links}
  </body>
</html>
"""


def write_page(path, title, links):
    lines = [f'    <a href="{html.escape(href)}">{html.escape(text)}</a><br>' for href, text in links]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(PAGE.format(title=html.escape(title), links="\n".join(lines)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output_dir", type=Path, help="directory to write the index to")
    args = parser.parse_args()

    projects = defaultdict(dict)
    for url in sys.stdin.read().split():
        filename = unquote(urlsplit(url).path.rsplit("/", 1)[-1])
        if not filename.endswith(".whl"):
            sys.exit(f"error: not a wheel URL: {url}")
        # Normalize the project name; see PEP 503.
        project = re.sub(r"[-_.]+", "-", filename.split("-")[0]).lower()
        projects[project][filename] = url

    write_page(args.output_dir / "index.html", "Simple index", [(f"{p}/", p) for p in sorted(projects)])
    for project, wheels in projects.items():
        links = [(wheels[f], f) for f in sorted(wheels, reverse=True)]
        write_page(args.output_dir / project / "index.html", f"Links for {project}", links)


if __name__ == "__main__":
    main()
