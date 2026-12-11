"""Check README links: HEAD (curl -sIL) then GET fallback; record status, final URL, and whether an
expected keyword appears in the body. Usage: python scripts/check_links.py links.tsv > results.tsv
links.tsv columns: url<TAB>expected_keyword"""
import subprocess, sys, datetime
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"


def curl(args):
    r = subprocess.run(["curl", "-s", "-L", "--max-time", "40", "-A", UA] + args, capture_output=True)
    return r.stdout


def check(url, kw):
    head = curl(["-I", "-o", "/dev/null", "-w", "%{http_code} %{url_effective}", url]).decode().split()
    hs, hf = (head + ["000", url])[:2]
    body = curl(["-w", "\n__STATUS__%{http_code} %{url_effective}", url])
    tail = body.rsplit(b"__STATUS__", 1)
    gs, gf = tail[1].decode().split() if len(tail) == 2 else ("000", url)
    content = tail[0]
    if content[:4] == b"%PDF":
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as fh:
            fh.write(content)
        content = subprocess.run(["pdftotext", fh.name, "-"], capture_output=True).stdout
        os.unlink(fh.name)
    ok_kw = (kw.lower().encode() in content.lower()) if kw else None
    return hs, hf, gs, gf, ok_kw


if __name__ == "__main__":
    today = datetime.date.today().isoformat()
    for line in open(sys.argv[1]):
        if not line.strip() or line.startswith("#"):
            continue
        url, kw = (line.rstrip("\n").split("\t") + [""])[:2]
        hs, hf, gs, gf, ok = check(url, kw)
        print("\t".join([url, hs, gs, gf, str(ok), today]), flush=True)
