"""Saves Caltrans PeMS District 4 data for the live replay page.

- data_live/raw: the live five-minute feed, one file per snapshot. The server keeps only the last
  ~35 minutes, so each poll downloads every listed snapshot that is not saved yet.
- data_live/daily: whole-day station 5-minute files (clearinghouse), published the next morning.
  The newest DAYS are fetched, so past days are there at once and gaps in the live feed get filled.
"""
import argparse, datetime, re, time, urllib.error, urllib.request
from pathlib import Path

URL = "https://pems.dot.ca.gov/feeds/D4/Data/5min/"
DAILY_URL = "https://pems.dot.ca.gov/feeds/clhouse/d04/{y}/{m:02d}/text/station_5min/"
LIVE = Path(__file__).resolve().parent.parent / "data_live"
OUT, DAILY = LIVE / "raw", LIVE / "daily"
DAYS = 3


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def save(url, path, log):
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(get(url))
    tmp.replace(path)
    log(f"saved {path.name}")


def poll(log):
    for n in sorted(set(re.findall(r'href="(5minagg_\d{14}\.txt)"', get(URL).decode()))):
        if not (OUT / n).exists():
            save(URL + n, OUT / n, log)
    for back in range(1, DAYS + 1):  # a day's file appears the next morning; 404 until then
        d = datetime.date.today() - datetime.timedelta(days=back)
        n = f"d04_text_station_5min_{d:%Y_%m_%d}.txt.gz"
        if not (DAILY / n).exists():
            try:
                save(DAILY_URL.format(y=d.year, m=d.month) + n, DAILY / n, log)
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--log")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    DAILY.mkdir(parents=True, exist_ok=True)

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
