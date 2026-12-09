"""Tell Bora (bora.au, a friend's wind map) how many kites the cam sees.

Bora shows it on its station page for the spot, as "3 kiters on the water ·
OnlyCams, 2 minutes ago", while it's under 10 minutes old (server/cams.ts in
Bora). Set on the Jetson only, in /srv/kitecam/config.json, because the token
is a secret and the spot says where the cam is:
{"bora": {"token": "...", "spot": "..."}}, plus an optional "url" (default
DEFAULT_URL). Without both nothing is sent.

The labelling service runs this once a minute, reading tracks.db; the camera
server never waits on the network for it. What it sends:
  - visibility: "good" while the camera server is detecting, "dark" after
    sunset (sun.py; detection is paused), "starting" until its first check
    after a start, and "offline" when it doesn't answer or hasn't checked
    for OFFLINE_S;
  - counts.kite, only while good and only when there are kites: the most
    kite tracks out at once in the last WINDOW_S, by notify.py's bar (seen
    in MIN_HITS+ checks, the model at least MIN_P sure), so Bora and the
    ntfy messages agree. Tracks reach tracks.db when they end, a few seconds
    after a kite is last seen. With no kites, counts is left out and Bora
    shows just the link to the cam: its "Nobody on the water" would claim
    more than the cam knows (it misses far-side kites, and doesn't count
    wingers, swimmers or boats);
  - confidence: the model's mean P over those tracks;
  - extras Bora keeps as sent but doesn't show yet: the window, how many
    tracks, the zones and areas (water.json) they ended in, and which model
    and live finder are running.
No station wind: BOM's terms don't allow passing it on.

    python3 bora.py          what it would send now, without sending
    python3 bora.py --send   send that once now
"""
import datetime
import json
import os
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from contextlib import closing

import finder
import notify
import sun

CHECK_EVERY_S = 60
WINDOW_S = 5 * 60
OFFLINE_S = 3 * 60
DEFAULT_URL = "https://bora.au/api/cams/onlycams"
APP_URL = os.environ.get("KITECAM_APP_URL", "http://127.0.0.1:5000")
WATER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "water.json")


def config(config_path):
    try:
        with open(config_path) as f:
            cfg = json.load(f).get("bora")
    except (OSError, ValueError):
        return None
    return cfg if cfg and cfg.get("token") and cfg.get("spot") else None


def visibility(config_path, app_url=APP_URL):
    """good, dark, starting or offline (see the top)."""
    if not sun.is_daylight(config_path):
        return "dark"
    try:
        with closing(urllib.request.urlopen(app_url + "/preview.json", timeout=10)) as r:
            state = json.loads(r.read().decode("utf-8"))
    except (OSError, ValueError):
        return "offline"
    ago = state.get("checked_s_ago")
    if ago is not None and ago > OFFLINE_S:
        return "offline"
    return "good" if state.get("ready") else "starting"


def kite_tracks(tracks_db, since, until):
    """(started, ended, kite_p, path) of the kite tracks seen between since
    and until, oldest first, leaving out ones that stayed put (masts), as
    notify.kite_tracks does."""
    if not os.path.exists(tracks_db):
        return []
    with closing(sqlite3.connect("file:%s?mode=ro" % tracks_db, uri=True, timeout=10)) as conn:
        if "kite_p" not in [r[1] for r in conn.execute("PRAGMA table_info(tracks)")]:
            return []
        rows = conn.execute(
            "SELECT started, ended, kite_p, path FROM tracks"
            " WHERE ended >= ? AND started <= ? AND hits >= ? AND ended - started >= ? AND kite_p >= ? ORDER BY started",
            (since, until, notify.MIN_HITS, notify.MIN_SECONDS, max(notify.MIN_P, finder.KITE_P))).fetchall()
    tracks = [(s, e, p, json.loads(path)) for s, e, p, path in rows]
    return [t for t in tracks if finder.moved(t[3]) >= finder.MIN_MOVE_PX]


def where(tracks, water_path=WATER_PATH):
    """How many of the tracks ended in each zone, and in each area."""
    with open(water_path) as f:
        cfg = json.load(f)
    zones, areas = cfg.get("zones", []), finder.load_areas(cfg)
    by_zone = dict((z["name"], 0) for z in zones)
    by_area = dict((a["name"], 0) for a in areas)
    for track in tracks:
        x, y, w, h = track[3][-1][1:5]
        cx, cy = x + w / 2.0, y + h / 2.0
        zone = finder.zone_of(cx, zones)
        if zone:
            by_zone[zone] += 1
        for name in finder.areas_of(cx, cy, areas):
            by_area[name] += 1
    return by_zone, by_area


def stamp(path):
    """A file's local modified time, to the minute, or None."""
    try:
        return datetime.datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y-%m-%dT%H:%M")
    except OSError:
        return None


def body(spot, tracks_db, now, seen):
    """What to send, given the visibility (seen)."""
    out = {"spot": spot, "observedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)), "visibility": seen}
    if seen != "good":
        return out
    tracks = kite_tracks(tracks_db, now - WINDOW_S, now)
    by_zone, by_area = where(tracks)
    n = notify.peak(tracks)
    if n:
        out["counts"] = {"kite": n}
        out["confidence"] = round(sum(t[2] for t in tracks) / len(tracks), 2)
    out.update(windowSeconds=WINDOW_S, tracks=len(tracks), zones=by_zone, areas=by_area,
               model=stamp(finder.MODEL_PATH), finder=finder.LIVE_METHOD)
    return out


def send(cfg, payload):
    req = urllib.request.Request(cfg.get("url", DEFAULT_URL), data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json", "User-Agent": "OnlyCams kitecam",
                                          "Authorization": "Bearer " + cfg["token"]}, method="POST")
    try:
        with closing(urllib.request.urlopen(req, timeout=20)) as r:
            r.read()
    except urllib.error.HTTPError as e:
        # Bora says what's wrong in a JSON error, e.g. a 400 for a bad field.
        raise RuntimeError("HTTP %d %s" % (e.code, e.read()[:300].decode("utf-8", "replace")))


def check(config_path, tracks_db, now, dry_run=False):
    """Send what the cam sees now. Returns it (or what would be sent), or None without a config."""
    cfg = config(config_path)
    if cfg is None and not dry_run:
        return None
    payload = body((cfg or {}).get("spot", "(spot from config)"), tracks_db, now, visibility(config_path))
    if not dry_run:
        send(cfg, payload)
    return payload


def run_forever(config_path, tracks_db):
    said = None
    while True:
        try:
            payload = check(config_path, tracks_db, time.time())
            line = payload and "bora: sending %s, %s" % (
                payload["visibility"], "%d kites" % payload["counts"]["kite"] if "counts" in payload else "no kites")
        except Exception as e:
            # Tried again next minute.
            line = "bora: not sent: %s" % e
        # Only changes, so the log doesn't get a line a minute.
        if line and line != said:
            print(line, flush=True)
            said = line
        time.sleep(CHECK_EVERY_S)


if __name__ == "__main__":
    data = os.environ.get("KITECAM_DATA_DIR", "/srv/kitecam/data")
    config_path = os.environ.get("KITECAM_CONFIG", "/srv/kitecam/config.json")
    cfg = config(config_path)
    print("config:", dict(cfg, token="(set)") if cfg else "none: add a bora token and spot to %s" % config_path)
    payload = check(config_path, os.path.join(data, "tracks.db"), time.time(), dry_run=True)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if sys.argv[1:] == ["--send"]:
        if cfg is None:
            sys.exit("not sent: no config")
        send(cfg, payload)
        print("sent")
