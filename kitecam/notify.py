"""Push notifications through ntfy when kiters are out.

Set on the Jetson only, in /srv/kitecam/config.json, because it names the
public page: {"ntfy": {"topic": "...", "url": "https://<public page>"}}, plus
an optional "server" (default https://ntfy.sh). Without it nothing is sent.

ntfy.sh's free plan allows 250 messages a day per home IP address, and
anyone can subscribe to a topic, so this announces kiting sessions, not
kites:
  - a session is kite tracks (seen in MIN_HITS+ checks over MIN_SECONDS+, the model at least
    MIN_P sure: stricter than the public boxes, since few tracks trigger it;
    and moving, see finder.MIN_MOVE_PX) with less than SESSION_GAP_S
    between them;
  - it's announced once it has MIN_TRACKS such tracks within WINDOW_S, so a
    single sighting the model lets through can't trigger it;
  - during a session, "Getting busy" goes out when at least BUSY_KITES are
    out at once and BUSY_STEP more than last announced;
  - at most one message every MIN_APART_S, and MAX_PER_DAY a day.
The message has no station wind: BOM's terms don't allow passing it on.

The labelling service runs this once a minute, reading tracks.db; the
camera server never waits on the network for it.

    python3 notify.py            what it would do now, without sending
    python3 notify.py --test T   send a sample message to topic T
"""
import datetime
import json
import os
import sys
import time
import sqlite3
import urllib.request
from contextlib import closing

import finder

CHECK_EVERY_S = 60
WINDOW_S = 15 * 60
MIN_TRACKS = 2
MIN_HITS = 3
# 3 checks spanned 2 s at one check a second; at two a second the time keeps
# the bar where it was, for old and new tracks alike.
MIN_SECONDS = 2.0
# 0.9 for now, with webcam/app.py CLIP_MIN_P (sails at 0.71-0.89 on 15 Dec 2026).
MIN_P = 0.9
SESSION_GAP_S = 30 * 60
MIN_APART_S = 15 * 60
MAX_PER_DAY = 20
BUSY_KITES = 2
BUSY_STEP = 2


def config(config_path):
    try:
        with open(config_path) as f:
            cfg = json.load(f).get("ntfy")
    except (OSError, ValueError):
        return None
    return cfg if cfg and cfg.get("topic") else None


def kite_tracks(tracks_db, since):
    """(started, ended, clip, path) of kite tracks that ended after since,
    oldest first. Tracks that stayed put (finder.MIN_MOVE_PX) are left out:
    they're masts."""
    with closing(sqlite3.connect("file:%s?mode=ro" % tracks_db, uri=True, timeout=10)) as conn:
        if "kite_p" not in [r[1] for r in conn.execute("PRAGMA table_info(tracks)")]:
            return []
        rows = conn.execute(
            "SELECT started, ended, clip, path FROM tracks WHERE ended >= ? AND hits >= ? AND ended - started >= ?"
            " AND kite_p >= ? ORDER BY started", (since, MIN_HITS, MIN_SECONDS, max(MIN_P, finder.KITE_P))).fetchall()
    tracks = [(started, ended, clip, json.loads(path)) for started, ended, clip, path in rows]
    return [t for t in tracks if finder.moved(t[3]) >= finder.MIN_MOVE_PX]


def peak(tracks):
    """The most tracks overlapping in time: about how many kites were out at once."""
    events = sorted([(t[0], 1) for t in tracks] + [(t[1], -1) for t in tracks])
    most = now = 0
    for _, step in events:
        now += step
        most = max(most, now)
    return most


def sessions(tracks):
    """Tracks (oldest first) in sessions: lists of tracks with less than
    SESSION_GAP_S between one and the next."""
    out = []
    end = None
    for t in tracks:
        if end is None or t[0] - end >= SESSION_GAP_S:
            out.append([])
        out[-1].append(t)
        end = t[1] if end is None else max(end, t[1])
    return out


def due(tracks, now, state):
    """("start" or "busy", the kite tracks of the last WINDOW_S) if a message
    is due, else None. tracks: the last day's kite tracks, oldest first;
    state: what was sent."""
    if not tracks:
        return None
    start = sessions(tracks)[-1][0][0]
    last_sent = state.get("last_sent", 0)
    recent = [t for t in tracks if t[1] >= now - WINDOW_S]
    if len(recent) < MIN_TRACKS or now - last_sent < MIN_APART_S:
        return None
    today = datetime.date.fromtimestamp(now).isoformat()
    if state.get("day") == today and state.get("sent_today", 0) >= MAX_PER_DAY:
        return None
    if last_sent < start:
        return "start", recent
    # Announced already: only news if it's got busier.
    if peak(recent) >= max(BUSY_KITES, state.get("peak", 0) + BUSY_STEP):
        return "busy", recent
    return None


def message(kind, recent, cfg):
    url = cfg.get("url", "").rstrip("/")
    n = peak(recent)
    if kind == "busy":
        # "detected": the camera misses some, so the count is a floor, not "up to".
        msg = {"title": "Getting busy", "message": "%d kites detected at once." % n}
    else:
        msg = {"title": "Kiters on the water",
               "message": ("1 kite detected in the last %d minutes." % (WINDOW_S // 60)
                           if n <= 1 else "%d kites detected at once in the last %d minutes." % (n, WINDOW_S // 60))}
    if url:
        msg["click"] = url + "/"
        clips = [t[2] for t in recent if t[2]]
        if clips:
            # By link: phones fetch it from the page's cache, not from ntfy's
            # attachment allowance. Clips are kept for a day.
            msg["attach"] = "%s/kites/%s" % (url, clips[-1])
    return msg


def send(cfg, msg):
    body = dict({"tags": ["kite"]}, **msg)
    body["topic"] = cfg["topic"]
    req = urllib.request.Request(cfg.get("server", "https://ntfy.sh").rstrip("/"),
                                 data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with closing(urllib.request.urlopen(req, timeout=30)) as r:
        r.read()


def load_state(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def check(config_path, tracks_db, state_path, now, dry_run=False):
    """Send the message if one is due. Returns it (or what would be sent), else None."""
    cfg = config(config_path)
    if not os.path.exists(tracks_db) or (cfg is None and not dry_run):
        return None
    state = load_state(state_path)
    found = due(kite_tracks(tracks_db, now - 24 * 3600), now, state)
    if found is None:
        return None
    kind, recent = found
    msg = message(kind, recent, cfg or {})
    if dry_run:
        return msg
    send(cfg, msg)
    today = datetime.date.fromtimestamp(now).isoformat()
    sent = state.get("sent_today", 0) if state.get("day") == today else 0
    tmp = state_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"last_sent": now, "day": today, "sent_today": sent + 1, "peak": peak(recent)}, f)
    os.replace(tmp, state_path)
    print("ntfy: sent to %s: %s" % (cfg["topic"], msg["message"]), flush=True)
    return msg


def run_forever(config_path, tracks_db, state_path):
    while True:
        try:
            check(config_path, tracks_db, state_path, time.time())
        except Exception as e:
            # Retried next minute; a refused send leaves the state alone.
            print("ntfy: not sent: %r" % e, flush=True)
        time.sleep(CHECK_EVERY_S)


if __name__ == "__main__":
    data = os.environ.get("KITECAM_DATA_DIR", "/srv/kitecam/data")
    config_path = os.environ.get("KITECAM_CONFIG", "/srv/kitecam/config.json")
    if len(sys.argv) == 3 and sys.argv[1] == "--test":
        cfg = dict(config(config_path) or {}, topic=sys.argv[2])
        msg = {"title": "Kiters on the water (test)", "message": "3 kites detected at once in the last 15 minutes."}
        if cfg.get("url"):
            msg["click"] = cfg["url"].rstrip("/") + "/"
        send(cfg, msg)
        print("sent a test to", sys.argv[2])
    else:
        print("config:", config(config_path))
        print("state:", load_state(os.path.join(data, "ntfy.json")))
        print("due now:", check(config_path, os.path.join(data, "tracks.db"), os.path.join(data, "ntfy.json"),
                                time.time(), dry_run=True))
