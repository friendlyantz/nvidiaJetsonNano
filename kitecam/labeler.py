#!/usr/bin/python3
"""Kite candidate finder and labelling page, for the home network only.

A background thread runs the finder on each new sample frame that
webcam/app.py saves, keeps a small crop of every candidate and lists them in a
SQLite database. The page shows the crops: tap the kites, save, and everything
else on the page counts as not a kite. Those labels train the kite model.

It never touches the camera, so it can be restarted at any time.
"""
import datetime
import glob
import ipaddress
import json
import os
import re
import sqlite3
import threading
import time
import traceback
import urllib.request
import xml.etree.ElementTree as ET
from contextlib import closing

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, render_template, request, send_file

import finder

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES_DIR = os.environ.get("KITECAM_SAMPLES_DIR", "/srv/kitecam/samples")
DATA_DIR = os.environ.get("KITECAM_DATA_DIR", "/srv/kitecam/data")
CROPS_DIR = os.path.join(DATA_DIR, "candidates")
DB_PATH = os.path.join(DATA_DIR, "kitecam.db")
WATER_PATH = os.path.join(HERE, "water.json")
PORT = int(os.environ.get("KITECAM_LABELER_PORT", "5001"))
SCAN_EVERY_S = 20
# To tell what's new, the previous sample must be about a minute old.
MAX_GAP_S = 150
PAGE_SIZE = 48

# RIDER: a person in the water, usually the dark spot below-left of a kite.
NOT_KITE, KITE, UNSURE, RIDER = 0, 1, 2, 3

# Wind from a nearby official station, for the spot-conditions work. The
# station is set in a config file on the Jetson, not in git, because it names
# the spot: {"wind": {"feed": <BOM state observations XML>, "wmo_id": "...",
# "name": "..."}}. BOM's anonymous FTP feed is the route it offers for scripts
# (its per-station web pages refuse them). Observations change every 10 min.
CONFIG_PATH = os.environ.get("KITECAM_CONFIG", "/srv/kitecam/config.json")
WIND_DB = os.path.join(DATA_DIR, "wind.db")
WIND_EVERY_S = 600
WIND_HOURS = (6, 22)  # local hours; nobody kites in the dark
WIND_SCHEMA = """
CREATE TABLE IF NOT EXISTS wind (
    observed TEXT PRIMARY KEY,  -- the station's local time
    speed_kt REAL,
    gust_kt REAL,
    dir_deg REAL,
    dir TEXT,
    fetched TEXT NOT NULL
);
"""

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames (
    path TEXT PRIMARY KEY,
    taken TEXT NOT NULL,
    candidates INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS candidates (
    id INTEGER PRIMARY KEY,
    frame TEXT NOT NULL,
    prev_frame TEXT NOT NULL,
    taken TEXT NOT NULL,
    x INTEGER NOT NULL,
    y INTEGER NOT NULL,
    w INTEGER NOT NULL,
    h INTEGER NOT NULL,
    area INTEGER NOT NULL,
    score REAL NOT NULL,
    busy INTEGER NOT NULL,
    crop TEXT NOT NULL,
    prev_crop TEXT NOT NULL,
    label INTEGER,
    labelled_at TEXT
);
CREATE INDEX IF NOT EXISTS candidates_todo ON candidates (label, busy, taken);
"""

app = Flask(__name__)
db_lock = threading.Lock()


def connect():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def now_text():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def taken_at(path):
    """When a sample was taken, from .../YYYY-MM-DD/HHMMSS.jpg, or None."""
    day = os.path.basename(os.path.dirname(path))
    try:
        return datetime.datetime.strptime(day + os.path.basename(path)[:6], "%Y-%m-%d%H%M%S")
    except ValueError:
        return None


class Scanner:
    def __init__(self):
        self.water = None
        self.water_mtime = None

    def load_water(self):
        # Reloaded when water.json changes, e.g. after the camera moves.
        mtime = os.path.getmtime(WATER_PATH)
        if mtime != self.water_mtime:
            self.water = finder.Water(WATER_PATH)
            self.water_mtime = mtime
            print("water area loaded, valid from %s" % self.water.valid_from, flush=True)

    def scan(self):
        self.load_water()
        with closing(connect()) as conn:
            done = {row[0] for row in conn.execute("SELECT path FROM frames")}
        prev = None
        for path in sorted(glob.glob(os.path.join(SAMPLES_DIR, "*", "*.jpg"))):
            taken = taken_at(path)
            if taken is None or taken < self.water.valid_from:
                continue
            if path not in done:
                if time.time() - os.path.getmtime(path) < 10:
                    break  # the camera server may still be writing it
                self.process(path, taken, prev)
            prev = (path, taken)

    def process(self, path, taken, prev):
        found, frame, before = [], None, None
        if prev is not None and (taken - prev[1]).total_seconds() <= MAX_GAP_S:
            frame, before = finder.load_frame(path), finder.load_frame(prev[0])
            if frame is not None and before is not None:
                found = finder.find(frame, before, self.water)

        # A frame can be checked again after the water area changes (delete
        # its row from frames). Skip candidates it already has, so labels stay.
        with closing(connect()) as conn:
            known = [(r[0] + r[2] // 2, r[1] + r[3] // 2) for r in conn.execute(
                "SELECT x, y, w, h FROM candidates WHERE frame = ?", (path,))]
        found = [c for c in found
                 if all(abs(c["x"] + c["w"] // 2 - kx) > 8 or abs(c["y"] + c["h"] // 2 - ky) > 8
                        for kx, ky in known)]

        rows = []
        day_dir = os.path.join(CROPS_DIR, taken.strftime("%Y-%m-%d"))
        if found:
            os.makedirs(day_dir, exist_ok=True)
        for c in found:
            cx, cy = c["x"] + c["w"] // 2, c["y"] + c["h"] // 2
            stem = os.path.join(day_dir, "%s_%d_%d" % (taken.strftime("%H%M%S"), cx, cy))
            cv2.imwrite(stem + ".png", finder.crop(frame, cx, cy))
            cv2.imwrite(stem + "_prev.png", finder.crop(before, cx, cy))
            rows.append((path, prev[0], taken.strftime("%Y-%m-%d %H:%M:%S"), c["x"], c["y"],
                         c["w"], c["h"], c["area"], c["score"], int(c["busy"]),
                         stem + ".png", stem + "_prev.png"))

        with db_lock, closing(connect()) as conn:
            conn.executemany(
                "INSERT INTO candidates (frame, prev_frame, taken, x, y, w, h, area, score, busy,"
                " crop, prev_crop) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
            conn.execute("INSERT OR REPLACE INTO frames (path, taken, candidates) VALUES (?, ?, ?)",
                         (path, taken.strftime("%Y-%m-%d %H:%M:%S"), len(found) + len(known)))
            conn.commit()


def scan_forever():
    scanner = Scanner()
    while True:
        try:
            scanner.scan()
        except Exception:
            traceback.print_exc()
        time.sleep(SCAN_EVERY_S)


def wind_config():
    try:
        with open(CONFIG_PATH) as f:
            return json.load(f).get("wind")
    except (OSError, ValueError):
        return None


def fetch_wind(cfg):
    """The configured station's latest observation, or None."""
    with closing(urllib.request.urlopen(cfg["feed"], timeout=60)) as r:
        root = ET.fromstring(r.read())
    for station in root.iter("station"):
        if station.get("wmo-id") != str(cfg["wmo_id"]):
            continue
        period = station.find("period")
        values = {el.get("type"): el.text for el in period.iter("element")}

        def number(key):
            try:
                return float(values[key])
            except (KeyError, TypeError, ValueError):
                return None

        return {"observed": period.get("time-local", "")[:19].replace("T", " "),
                "speed_kt": number("wind_spd"), "gust_kt": number("wind_gust_spd"),
                "dir_deg": number("wind_dir_deg"), "dir": values.get("wind_dir")}
    return None


def poll_wind_forever():
    with closing(sqlite3.connect(WIND_DB, timeout=10)) as conn:
        conn.executescript(WIND_SCHEMA)
    while True:
        cfg = wind_config()
        if cfg and WIND_HOURS[0] <= datetime.datetime.now().hour < WIND_HOURS[1]:
            try:
                obs = fetch_wind(cfg)
                if obs and obs["observed"]:
                    with closing(sqlite3.connect(WIND_DB, timeout=10)) as conn:
                        conn.execute("INSERT OR IGNORE INTO wind (observed, speed_kt, gust_kt, dir_deg, dir,"
                                     " fetched) VALUES (?, ?, ?, ?, ?, ?)",
                                     (obs["observed"], obs["speed_kt"], obs["gust_kt"], obs["dir_deg"],
                                      obs["dir"], now_text()))
                        conn.commit()
            except Exception as e:
                print("wind not fetched: %r" % e, flush=True)
        time.sleep(WIND_EVERY_S)


def from_lan():
    # Same rule as webcam/app.py: anything that came through Cloudflare
    # carries CF-Connecting-IP. This port isn't on the tunnel anyway.
    if "CF-Connecting-IP" in request.headers:
        return False
    try:
        return ipaddress.ip_address(request.remote_addr).is_private
    except ValueError:
        return False


@app.before_request
def lan_only():
    if not from_lan():
        abort(403)


def candidate(cid):
    with closing(connect()) as conn:
        row = conn.execute("SELECT * FROM candidates WHERE id = ?", (cid,)).fetchone()
    if row is None:
        abort(404)
    return row


@app.route("/")
def index():
    # ?review=1 pages through what's already marked not kite, strongest
    # first (kites stand out most), to catch any that were missed.
    review = request.args.get("review") == "1"
    page = max(0, request.args.get("page", 0, type=int))
    with closing(connect()) as conn:
        if review:
            todo = conn.execute(
                "SELECT id, taken, score, busy FROM candidates WHERE label = ?"
                " ORDER BY score DESC, taken DESC LIMIT ? OFFSET ?",
                (NOT_KITE, PAGE_SIZE, page * PAGE_SIZE)).fetchall()
        else:
            # Quiet spots first, newest first: that's where kites show up.
            todo = conn.execute(
                "SELECT id, taken, score, busy FROM candidates WHERE label IS NULL"
                " ORDER BY busy, taken DESC, score DESC LIMIT ?", (PAGE_SIZE,)).fetchall()
        counts = {row[0]: row[1] for row in conn.execute(
            "SELECT IFNULL(label, -1), COUNT(*) FROM candidates GROUP BY label")}
        days = conn.execute(
            "SELECT substr(taken, 1, 10) AS day, COUNT(*) AS n FROM candidates"
            " WHERE label IS NULL GROUP BY day ORDER BY day DESC").fetchall()
        frames = conn.execute("SELECT COUNT(*), MAX(taken) FROM frames").fetchone()
    more = review and len(todo) == PAGE_SIZE
    return render_template("label.html", todo=todo, days=days, frames=frames,
                           review=review, page=page, more=more,
                           kites=counts.get(KITE, 0), riders=counts.get(RIDER, 0),
                           not_kites=counts.get(NOT_KITE, 0),
                           unsure=counts.get(UNSURE, 0), unlabelled=counts.get(-1, 0))


@app.route("/crop/<int:cid>.png")
def crop_image(cid):
    row = candidate(cid)
    path = row["prev_crop"] if request.args.get("prev") else row["crop"]
    if not os.path.exists(path):
        abort(404)
    return send_file(path, mimetype="image/png", max_age=86400)


@app.route("/context/<int:cid>.jpg")
def context_image(cid):
    """A wider view around a candidate, to see where it is."""
    row = candidate(cid)
    frame = finder.load_frame(row["frame"])
    if frame is None:
        abort(404)
    w, h = 640, 320
    x0 = min(max(row["x"] + row["w"] // 2 - w // 2, 0), frame.shape[1] - w)
    y0 = min(max(row["y"] + row["h"] // 2 - h // 2, 0), frame.shape[0] - h)
    view = frame[y0:y0 + h, x0:x0 + w].copy()
    cv2.rectangle(view, (row["x"] - x0 - 6, row["y"] - y0 - 6),
                  (row["x"] - x0 + row["w"] + 6, row["y"] - y0 + row["h"] + 6), (0, 0, 255), 1)
    view = cv2.resize(view, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    ok, jpeg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return Response(jpeg.tobytes(), mimetype="image/jpeg")


@app.route("/area.jpg")
def area_image():
    """The latest frame with the water area drawn on it, to check the outline."""
    files = [f for f in sorted(glob.glob(os.path.join(SAMPLES_DIR, "*", "*.jpg")))[-3:]
             if time.time() - os.path.getmtime(f) >= 10]
    frame = finder.load_frame(files[-1]) if files else None
    if frame is None:
        abort(404)
    with open(WATER_PATH) as f:
        cfg = json.load(f)
    poly = np.array(cfg["polygon"], np.int32)
    x, y, w, h = cv2.boundingRect(poly)
    x0, y0 = max(0, x - 120), max(0, y - 80)
    x1, y1 = min(frame.shape[1], x + w + 120), min(frame.shape[0], y + h + 80)
    view = frame[y0:y1, x0:x1].copy()
    cv2.polylines(view, [poly - [x0, y0]], True, (0, 0, 255), 2)
    # Zones: dashed boundaries across the area, names along the top.
    for z in cfg.get("zones", []):
        zx = z["from_x"] - x0
        if 0 < zx < view.shape[1]:
            for yy in range(y - y0, y + h - y0, 10):
                cv2.line(view, (zx, yy), (zx, yy + 5), (255, 200, 0), 2)
        lx = max(z["from_x"], x) - x0 + 6
        if lx < view.shape[1] - 60:
            cv2.putText(view, "%s (x %d-%d)" % (z["name"], z["from_x"], z["to_x"]), (lx, y - y0 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
    ok, jpeg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return Response(jpeg.tobytes(), mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@app.route("/label", methods=["POST"])
def save_labels():
    data = request.get_json(force=True)
    stamp = now_text()
    updates = [(value, stamp, int(cid))
               for key, value in (("kite", KITE), ("rider", RIDER), ("unsure", UNSURE),
                                  ("not", NOT_KITE))
               for cid in data.get(key, [])]
    with db_lock, closing(connect()) as conn:
        conn.executemany("UPDATE candidates SET label = ?, labelled_at = ? WHERE id = ?", updates)
        conn.commit()
    return jsonify(saved=len(updates))


@app.route("/no-kites", methods=["POST"])
def no_kites_that_day():
    """Mark every unlabelled candidate of one day as not a kite."""
    day = (request.get_json(force=True) or {}).get("day", "")
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", day):
        abort(400)
    with db_lock, closing(connect()) as conn:
        n = conn.execute("UPDATE candidates SET label = ?, labelled_at = ?"
                         " WHERE label IS NULL AND substr(taken, 1, 10) = ?",
                         (NOT_KITE, now_text(), day)).rowcount
        conn.commit()
    return jsonify(saved=n)


if __name__ == "__main__":
    os.makedirs(CROPS_DIR, exist_ok=True)
    with closing(connect()) as conn:
        conn.executescript(SCHEMA)
    scanner_thread = threading.Thread(target=scan_forever, daemon=True)
    scanner_thread.start()
    threading.Thread(target=poll_wind_forever, daemon=True).start()
    app.run("0.0.0.0", port=PORT)
