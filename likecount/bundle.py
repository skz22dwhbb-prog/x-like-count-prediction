"""Bundle the local app, including the fitted count regressor, with no runtime dependencies."""

import argparse
import base64
import hashlib
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "web"


def bundle():
    page = (WEB / "index.html").read_text(encoding="utf-8")
    style = (WEB / "style.css").read_text(encoding="utf-8")
    page = page.replace('<link rel="stylesheet" href="style.css">', f"<style>{style}</style>")
    hashes = []
    for name in ("model", "score", "app"):
        script = (WEB / f"{name}.js").read_text(encoding="utf-8")
        if "</script" in script.lower():
            raise ValueError(f"Unexpected closing tag in {name}.js")
        digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
        hashes.append(f"'sha256-{digest}'")
        page = page.replace(f'<script src="{name}.js"></script>', f"<script>{script}</script>")
    return page.replace("script-src 'self'", "script-src " + " ".join(hashes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path, help="New standalone HTML file")
    path = parser.parse_args().dest
    page = bundle()
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(page)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
