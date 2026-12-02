"""Package the local site (web/) for the shareable Claude artifact, into results/artifact/.

The artifact wraps its entry page in its own <html><head><body> skeleton, so index.html is
published as a fragment (title, fonts, style and body content). testing.html and
undervalued.html ship beside it as full documents, and the data goes under data/."""
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB, OUT = ROOT / "web", ROOT / "results" / "artifact"


def fragment(html):
    head = re.search(r"<head>(.*?)</head>", html, re.S).group(1)
    head = re.sub(r'<meta (charset|name="viewport")[^>]*>\s*', "", head)
    body = re.search(r"<body[^>]*>(.*)</body>", html, re.S).group(1)
    return head.strip() + "\n" + body.strip() + "\n"


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "data").mkdir(parents=True)
    (OUT / "index.html").write_text(fragment((WEB / "index.html").read_text()))
    for f in ("testing.html", "undervalued.html"):
        shutil.copy(WEB / f, OUT / f)
    for f in (WEB / "data").glob("*.json"):
        shutil.copy(f, OUT / "data" / f.name)
    for f in sorted(OUT.rglob("*")):
        if f.is_file():
            print(f.relative_to(OUT), f.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
