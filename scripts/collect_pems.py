"""Saves the Caltrans PeMS District 4 five-minute feed to data_live/raw, one file per snapshot.

The server keeps only the last ~35 minutes, so each poll downloads every listed snapshot that is
not saved yet. After a shutdown, gaps longer than that stay missing (later read as 0.0, masked).
"""
import argparse, re, time, urllib.request
from pathlib import Path

URL = "https://pems.dot.ca.gov/feeds/D4/Data/5min/"
OUT = Path(__file__).resolve().parent.parent / "data_live" / "raw"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def poll(log):
    names = sorted(set(re.findall(r'href="(5minagg_\d{14}\.txt)"', get(URL).decode())))
    for n in names:
        if not (OUT / n).exists():
            tmp = OUT / (n + ".part")
            tmp.write_bytes(get(URL + n))
            tmp.replace(OUT / n)
            log(f"saved {n}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--log")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    def log(msg):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
        if args.log:
            with open(args.log, "a") as f:
                f.write(line + "\n")
        else:
            print(line, flush=True)

    while True:
        try:
            poll(log)
        except Exception as e:  # network hiccups: try again next round
            log(f"error: {e}")
        time.sleep(240)
