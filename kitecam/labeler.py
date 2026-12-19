#!/usr/bin/python3
"""Kite candidate finder and labelling page, for the home network only.

A background thread runs the finder on each new sample frame that
webcam/app.py saves, keeps a small crop of every candidate and lists them in a
SQLite database. The page shows the crops: tap the kites, save, and everything
else on the page counts as not a kite. Those labels train the kite model.
Once a kite model is live, it scores each unlabelled crop. The rider queue
uses a separate rider model and records its own negatives. Kites the
finder misses (white ones against the far shore, mostly) can be added by hand
on /add: click one on a recent sample and its crop is saved, labelled. A
tile whose kite sits off-centre can be fixed from its "where" view: tap the
kite there and a crop centred on it is saved the same way.

It never touches the camera, so it can be restarted at any time.
"""
import datetime
import glob
import ipaddress
import json
import os
import re
import shutil
import sqlite3
import threading
import time
import traceback
import urllib.request
import xml.etree.ElementTree as ET
from contextlib import closing

import cv2
import numpy as np
from PIL import Image
from flask import Flask, Response, abort, jsonify, render_template, request, send_file

import bora
import camwatch
import disappearance
import finder
import notify
import sun

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES_DIR = os.environ.get("KITECAM_SAMPLES_DIR", "/srv/kitecam/samples")
DATA_DIR = os.environ.get("KITECAM_DATA_DIR", "/srv/kitecam/data")
CROPS_DIR = os.path.join(DATA_DIR, "candidates")
DB_PATH = os.path.join(DATA_DIR, "kitecam.db")
WATER_PATH = os.path.join(HERE, "water.json")
PORT = int(os.environ.get("KITECAM_LABELER_PORT", "5001"))
SCAN_EVERY_S = 20
# Unlabelled crops scored per model call; a short rest between calls keeps
# the rescoring after a new model off the live detector's back.
SCORE_BATCH = 64
RIDER_MODEL_PATH = os.environ.get("KITECAM_RIDER_MODEL", "/srv/kitecam/models/rider.onnx")
# Backfill a few batches per scan so old labels don't delay new samples.
RIDER_SCORE_BATCHES = 8
# The live detector finds candidates by what changed (finder.find_changed).
# Of those, each sample adds the ones the model thinks might be kites, up to
# CHANGED_PER_SAMPLE: missed kites, and the mistakes the live view would
# show (palm fronds, moored yachts) for the model to learn from.
CHANGED_MIN_P = 0.3
CHANGED_PER_SAMPLE = 10
# The search model's spots (webcam/app.py saves them beside each sample as
# .spots.json): the ones the rules didn't offer and the model gives at least
# SEARCH_MIN_P, up to SEARCH_PER_SAMPLE, likeliest first. Mostly far kites
# and still things (masts, hulls, specks on the horizon) the model can only
# learn from here. Their crops end in _search.png.
SEARCH_MIN_P = 0.1
SEARCH_PER_SAMPLE = 4
SEARCH_SAME_PX = finder.px(12)
# Candidates closer than this are the same spot (pixels scale with the lens, finder.px).
SAME_PX = finder.px(8)
# The seconds after each sample (webcam/app.py BURSTS_DIR): each crop gets a
# short loop, CROP_loop.gif, so the page shows what moves. A sample waits up
# to BURST_WAIT_S for its burst, then goes ahead without loops.
BURSTS_DIR = os.environ.get("KITECAM_BURSTS_DIR", "/srv/kitecam/bursts")
BURST_FRAMES = 8
BURST_WAIT_S = 30
LOOP_FRAME_MS = 250   # double speed, like the public clips
LOOP_COLOURS = 64     # one palette for all frames
LOOP_KEEP_DAYS = 7    # then the loops go (~40 KB each; the crops stay)
# Crops nobody labelled and the minute samples go after KEEP_DAYS (together
# ~0.5-0.9 GB a day on the narrower lens, nothing else removes them).
# Labelled crops stay: they're the training data (and mise run sync copies
# them to the laptop). The frames table keeps its rows, so a sample is never
# checked twice.
KEEP_DAYS = 30
# To tell what's new, the previous sample must be about a minute old.
MAX_GAP_S = 150
PAGE_SIZE = 48
# The queue leaves out crops the model is sure about (P under SURE_NOT_P or at
# least SURE_KITE_P), apart from one in CHECK_EVERY as a check that it's still
# right. On 14 Dec 2026, 85% of the day's ~2,900 crops were that sure, and a
# model that hadn't seen them got 12 of those 1,155 wrong. Its other mistakes,
# 46 of 212, were in between. ?all=1 shows every crop.
SURE_NOT_P = 0.02
SURE_KITE_P = 0.98
CHECK_EVERY = 20
QUEUED = "label IS NULL AND (kite_p IS NULL OR (kite_p >= %s AND kite_p < %s) OR id %% %d = 0)" % (
    SURE_NOT_P, SURE_KITE_P, CHECK_EVERY)
# /add: how many recent samples it can step back through, the box an added
# kite gets (its real size isn't known), and how close a click must be to a
# candidate the finder already has to relabel that one instead.
ADD_SAMPLES = 30
ADD_BOX = finder.px(4)
ADD_SNAP_PX = finder.px(6)
# The labelling page's "where" view: this many pixels square around a
# candidate, enough to re-centre on a kite anywhere in its crop.
AROUND = finder.px(160)
SAMPLE_NAME = re.compile(r"^\d{4}-\d{2}-\d{2}/\d{6}(_band_\d+_\d+)?\.jpg$")

# RIDER: a person in the water, usually the dark spot below-left of a kite.
# WING: a handheld wing or sail at the rider (wing foilers, windsurfers). A
# kite foiler's kite is still KITE and the person still RIDER.
NOT_KITE, KITE, UNSURE, RIDER, WING = 0, 1, 2, 3, 4
REVIEW_FILTERS = {
    "kites": (KITE, "kite", "Kite labels"),
    "riders": (RIDER, "rider", "Rider labels"),
    "missed-kites": (NOT_KITE, "kite", "Possible missed kites"),
    "missed-riders": (NOT_KITE, "rider", "Possible missed riders"),
}
REVIEW_STATES = {NOT_KITE: "not", KITE: "kite", RIDER: "rider"}
AREA_BGR = (233, 133, 144)  # #9085e9, violet: named areas like west beach

# Wind from a nearby official station, for the spot-conditions work. The
# station is set in a config file on the Jetson, not in git, because it names
# the spot: {"wind": {"feed": <BOM state observations XML>, "wmo_id": "...",
# "name": "..."}}. BOM's anonymous FTP feed is the route it offers for scripts
# (its per-station web pages refuse them). Observations change every 10 min.
CONFIG_PATH = os.environ.get("KITECAM_CONFIG", "/srv/kitecam/config.json")
WIND_DB = os.path.join(DATA_DIR, "wind.db")
# Kite tracks logged by the camera server's live detector (read-only here).
TRACKS_DB = os.environ.get("KITECAM_TRACKS_DB", os.path.join(DATA_DIR, "tracks.db"))
BIN_S = 600
# Map colours by station wind, light = stronger (validated ordinal ramp on
# the dark surface). Upper bounds in knots; None = no reading near the track.
WIND_BANDS = [(12, "#3987e5", "under 12 kt"), (18, "#6da7ec", "12-18 kt"),
              (24, "#9ec5f4", "18-24 kt"), (999, "#cde2fb", "24 kt and up")]
NO_WIND = ("#898781", "no wind reading")
WIND_EVERY_S = 600
WIND_SCHEMA = """
CREATE TABLE IF NOT EXISTS wind (
    observed TEXT PRIMARY KEY,  -- the station's local time
    speed_kt REAL,
    gust_kt REAL,
    dir_deg REAL,
    dir TEXT,
    fetched TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS forecast (
    hour TEXT PRIMARY KEY,      -- local time, on the hour
    speed_kt REAL,
    gust_kt REAL,
    dir_deg REAL,
    fetched TEXT NOT NULL
);
"""
# Hourly wind forecast from Open-Meteo (CC BY 4.0, credited on the public
# page) for config.json's "forecast": {"lat": ..., "lon": ...}, a point on the
# water rounded to 0.1 degree (over land the model's gusts are double). Without
# it, no forecast. Fetched every FORECAST_EVERY_S while it's light.
FORECAST_URL = ("https://api.open-meteo.com/v1/forecast?latitude=%s&longitude=%s"
                "&hourly=wind_speed_10m,wind_gusts_10m,wind_direction_10m"
                "&wind_speed_unit=kn&timezone=auto&forecast_days=2")
FORECAST_EVERY_S = 3600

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
    labelled_at TEXT,
    not_rider_at TEXT, -- marked Not rider independently of the kite label
    kite_p REAL,    -- the model's P(kite), for unlabelled and not-kite crops; NULL without a model
    p_model INTEGER, -- st_mtime_ns of the model file that gave kite_p
    rider_p REAL,
    rider_model INTEGER, -- st_mtime_ns of the model file that gave rider_p
    added INTEGER,  -- 1: added by hand on /add (the finder missed it)
    changed INTEGER -- 1: from the live finder (what changed), kept because the model thought kite
);
CREATE INDEX IF NOT EXISTS candidates_todo ON candidates (label, busy, taken);
"""

app = Flask(__name__)
db_lock = threading.Lock()


def connect():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def migrate(conn):
    """Columns added since the table was first made."""
    have = [r[1] for r in conn.execute("PRAGMA table_info(candidates)")]
    for name, kind in (("kite_p", "REAL"), ("p_model", "INTEGER"), ("added", "INTEGER"), ("changed", "INTEGER"),
                       ("rider_p", "REAL"), ("rider_model", "INTEGER"), ("not_rider_at", "TEXT")):
        if name not in have:
            conn.execute("ALTER TABLE candidates ADD COLUMN %s %s" % (name, kind))
    conn.commit()


def now_text():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def burst_path(sample):
    """Where webcam/app.py writes a band sample's burst."""
    return os.path.join(BURSTS_DIR, os.path.basename(os.path.dirname(sample)), os.path.basename(sample))


def loop_path(crop):
    return crop[:-4] + "_loop.gif"


def save_loops(sample, crops):
    """A looping GIF for each (crop path, cx, cy) of one sample, from its
    burst; nothing if there's no burst."""
    m = finder.BAND_NAME.search(sample)
    strip = cv2.imread(burst_path(sample)) if m else None
    if strip is None or not crops:
        return
    bx, by = int(m.group(1)), int(m.group(2))
    h = strip.shape[0] // BURST_FRAMES
    parts = [strip[i * h:(i + 1) * h] for i in range(BURST_FRAMES)]
    for crop_file, cx, cy in crops:
        # All frames stacked and reduced together, so they share one palette
        # (works on the Jetson's old Pillow too). No dithering: its speckle
        # would look like movement.
        tall = np.vstack([finder.crop(part, cx - bx, cy - by) for part in parts])
        tall = Image.fromarray(cv2.cvtColor(tall, cv2.COLOR_BGR2RGB)).convert(
            "P", palette=Image.ADAPTIVE, colors=LOOP_COLOURS, dither=Image.NONE)
        n = finder.CUT
        images = [tall.crop((0, i * n, n, (i + 1) * n)) for i in range(len(parts))]
        images[0].save(loop_path(crop_file), "GIF", save_all=True, append_images=images[1:],
                       duration=LOOP_FRAME_MS, loop=0)


def prune_loops():
    """Delete the loops of days past LOOP_KEEP_DAYS (a week of them, so a
    labeller that was off for a few days still catches up)."""
    today = datetime.date.today()
    for n in range(LOOP_KEEP_DAYS, LOOP_KEEP_DAYS + 7):
        day = (today - datetime.timedelta(days=n)).strftime("%Y-%m-%d")
        for path in glob.glob(os.path.join(CROPS_DIR, day, "*_loop.gif")):
            try:
                os.remove(path)
            except OSError:
                pass


def prune_old():
    """Delete unlabelled crops (and their rows) and sample days older than KEEP_DAYS."""
    cutoff = datetime.date.today() - datetime.timedelta(days=KEEP_DAYS)
    with db_lock, closing(connect()) as conn:
        rows = conn.execute("SELECT id, crop, prev_crop FROM candidates"
                            " WHERE label IS NULL AND not_rider_at IS NULL AND taken < ?",
                            (cutoff.strftime("%Y-%m-%d"),)).fetchall()
        for _, crop, prev in rows:
            for path in (crop, prev, crop and loop_path(crop)):
                try:
                    if path:
                        os.remove(path)
                except OSError:
                    pass
        conn.executemany("DELETE FROM candidates WHERE id = ?", [(r[0],) for r in rows])
        conn.commit()
    days = [d for d in os.listdir(SAMPLES_DIR)
            if re.match(r"^\d{4}-\d{2}-\d{2}$", d) and d < cutoff.strftime("%Y-%m-%d")]
    for d in days:
        shutil.rmtree(os.path.join(SAMPLES_DIR, d), ignore_errors=True)
    if rows or days:
        print("pruned %d unlabelled crops and %d sample days before %s" % (len(rows), len(days), cutoff), flush=True)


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
        self.model = None
        self.model_mtime = None
        self.rider_model = None
        self.rider_model_mtime = None

    def load_water(self):
        # Reloaded when water.json changes, e.g. after the camera moves.
        mtime = os.path.getmtime(WATER_PATH)
        if mtime != self.water_mtime:
            self.water = finder.Water(WATER_PATH)
            self.water_mtime = mtime
            print("water area loaded, valid from %s" % self.water.valid_from, flush=True)

    def load_model(self):
        # The live detector's model, reloaded when a new one is deployed.
        mtime = model_mtime(finder.MODEL_PATH)
        if mtime != self.model_mtime:
            self.model_mtime = mtime
            self.model = finder.KiteModel.load(finder.MODEL_PATH) if mtime else None
            print("labelling order: %s" % ("model, least sure first" if self.model else "no model"), flush=True)

    def score(self):
        """P(kite) for crops the current model hasn't scored yet: new ones,
        and all of them again after a new model is deployed. Unlabelled crops
        first, then positives for review, then crops marked not kite."""
        self.load_model()
        if self.model is None:
            return
        self.score_crops(self.model, self.model_mtime, "kite_p", "p_model", KITE)

    def score_riders(self):
        mtime = model_mtime(RIDER_MODEL_PATH)
        if mtime != self.rider_model_mtime:
            self.rider_model = finder.CropModel.load(RIDER_MODEL_PATH) if mtime is not None else None
            self.rider_model_mtime = mtime
        if self.rider_model is not None:
            try:
                self.score_crops(self.rider_model, mtime, "rider_p", "rider_model", RIDER, RIDER_SCORE_BATCHES)
            except cv2.error:
                self.rider_model = None
                traceback.print_exc()

    def score_crops(self, model, mtime, probability, version, positive, batches=None):
        while batches is None or batches > 0:
            with closing(connect()) as conn:
                rows = conn.execute(
                    "SELECT id, crop FROM candidates WHERE (label IS NULL OR label IN (?, ?))"
                    " AND ({0} IS NULL OR {0} != ?)".format(version) +
                    " ORDER BY label IS NOT NULL, label = ?, id DESC LIMIT ?",
                    (positive, NOT_KITE, mtime, NOT_KITE, SCORE_BATCH)).fetchall()
            if not rows:
                return
            crops = [cv2.imread(r["crop"]) for r in rows]
            ok = [i for i, c in enumerate(crops) if c is not None and c.shape[:2] in ((finder.CUT,) * 2, (finder.CROP,) * 2)]
            ps = [None] * len(rows)
            if ok:
                for i, p in zip(ok, model.p_positive([crops[i] for i in ok])):
                    ps[i] = round(p, 4)
            with db_lock, closing(connect()) as conn:
                conn.executemany("UPDATE candidates SET %s = ?, %s = ? WHERE id = ?" % (probability, version),
                                 [(p, mtime, r["id"]) for p, r in zip(ps, rows)])
                conn.commit()
            if batches is not None:
                batches -= 1
            time.sleep(0.5)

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
                age = time.time() - os.path.getmtime(path)
                if age < 10:
                    break  # the camera server may still be writing it
                if (age < BURST_WAIT_S and finder.BAND_NAME.search(path)
                        and os.path.isdir(os.path.dirname(burst_path(path)))
                        and not os.path.exists(burst_path(path))):
                    break  # its burst is still being collected
                self.process(path, taken, prev)
            prev = (path, taken)

    def changed_kites(self, frame, before, found):
        """The live finder's candidates the model gives at least
        CHANGED_MIN_P, likeliest first, leaving out spots already found."""
        self.load_model()
        if self.model is None:
            return []
        near = lambda a, b: (abs(a["x"] + a["w"] // 2 - b["x"] - b["w"] // 2) <= SAME_PX
                             and abs(a["y"] + a["h"] // 2 - b["y"] - b["h"] // 2) <= SAME_PX)
        cands = [c for c in finder.find_changed(frame, before, self.water) if not any(near(c, f) for f in found)]
        if not cands:
            return []
        crops = [finder.crop(frame, c["x"] + c["w"] // 2, c["y"] + c["h"] // 2) for c in cands]
        ranked = sorted(zip(self.model.p_kite(crops), cands, crops), key=lambda item: -item[0])
        kept = []
        for p, c, crop in ranked:
            if p < CHANGED_MIN_P or len(kept) >= CHANGED_PER_SAMPLE:
                break
            # A departure can reveal texture (boats, masts) which passes
            # the finder's current-frame standout check. Only filter this
            # source and let the next ranked candidate fill its slot.
            cx, cy = c["x"] + c["w"] // 2, c["y"] + c["h"] // 2
            if p < 0.9 and disappearance.disappeared(crop, finder.crop(before, cx, cy)):
                continue
            c.update(busy=False, changed=True, kite_p=round(p, 4))
            kept.append(c)
        return kept

    def search_kites(self, path, frame, found):
        """The search model's spots for this sample that the rules didn't
        offer and the model gives at least SEARCH_MIN_P, likeliest first."""
        self.load_model()
        try:
            with open(path[:-4] + ".spots.json") as f:
                spots = json.load(f)
        except (OSError, ValueError):
            return []
        if self.model is None:
            return []
        spots = [(int(cx), int(cy), float(s)) for cx, cy, s in spots
                 if all(abs(cx - c["x"] - c["w"] // 2) > SEARCH_SAME_PX or abs(cy - c["y"] - c["h"] // 2) > SEARCH_SAME_PX
                        for c in found)]
        if not spots:
            return []
        ps = self.model.p_kite([finder.crop(frame, cx, cy) for cx, cy, _ in spots])
        kept = sorted(((p, spot) for p, spot in zip(ps, spots) if p >= SEARCH_MIN_P), key=lambda ps: -ps[0])
        return [{"x": cx - 2, "y": cy - 2, "w": 4, "h": 4, "area": 16, "score": round(s, 3), "busy": False,
                 "search": True, "kite_p": round(p, 4)} for p, (cx, cy, s) in kept[:SEARCH_PER_SAMPLE]]

    def process(self, path, taken, prev):
        found, frame, before = [], None, None
        if prev is not None and (taken - prev[1]).total_seconds() <= MAX_GAP_S:
            frame, before = finder.load_frame(path), finder.load_frame(prev[0])
            if frame is not None and before is not None:
                found = finder.find(frame, before, self.water)
                found += self.changed_kites(frame, before, found)
                found += self.search_kites(path, frame, found)

        # A frame can be checked again after the water area changes (delete
        # its row from frames). Skip candidates it already has, so labels stay.
        with closing(connect()) as conn:
            known = [(r[0] + r[2] // 2, r[1] + r[3] // 2) for r in conn.execute(
                "SELECT x, y, w, h FROM candidates WHERE frame = ?", (path,))]
        found = [c for c in found
                 if all(abs(c["x"] + c["w"] // 2 - kx) > SAME_PX or abs(c["y"] + c["h"] // 2 - ky) > SAME_PX
                        for kx, ky in known)]

        rows, loops = [], []
        day_dir = os.path.join(CROPS_DIR, taken.strftime("%Y-%m-%d"))
        if found:
            os.makedirs(day_dir, exist_ok=True)
        for c in found:
            cx, cy = c["x"] + c["w"] // 2, c["y"] + c["h"] // 2
            stem = os.path.join(day_dir, "%s_%d_%d%s" % (taken.strftime("%H%M%S"), cx, cy,
                                                          "_search" if c.get("search") else ""))
            cv2.imwrite(stem + ".png", finder.crop(frame, cx, cy))
            cv2.imwrite(stem + "_prev.png", finder.crop(before, cx, cy))
            loops.append((stem + ".png", cx, cy))
            rows.append((path, prev[0], taken.strftime("%Y-%m-%d %H:%M:%S"), c["x"], c["y"],
                         c["w"], c["h"], c["area"], c["score"], int(c["busy"]),
                         stem + ".png", stem + "_prev.png", 1 if c.get("changed") else None,
                         c.get("kite_p"), self.model_mtime if c.get("kite_p") is not None else None))
        try:
            save_loops(path, loops)
        except Exception:
            traceback.print_exc()  # the crops still count without their loops

        with db_lock, closing(connect()) as conn:
            conn.executemany(
                "INSERT INTO candidates (frame, prev_frame, taken, x, y, w, h, area, score, busy,"
                " crop, prev_crop, changed, kite_p, p_model) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows)
            conn.execute("INSERT OR REPLACE INTO frames (path, taken, candidates) VALUES (?, ?, ?)",
                         (path, taken.strftime("%Y-%m-%d %H:%M:%S"), len(found) + len(known)))
            conn.commit()


def model_mtime(path):
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return None


def scan_forever():
    scanner = Scanner()
    pruned = None
    while True:
        try:
            scanner.scan()
            scanner.score_riders()
            scanner.score()
            if pruned != datetime.date.today():
                pruned = datetime.date.today()
                prune_loops()
                prune_old()
        except Exception:
            traceback.print_exc()
        time.sleep(SCAN_EVERY_S)


def wind_config(key="wind"):
    try:
        with open(CONFIG_PATH) as f:
            return json.load(f).get(key)
    except (OSError, ValueError):
        return None


def fetch_forecast(point):
    """[(local hour "YYYY-MM-DD HH:00:00", speed kt, gust kt, direction deg)]."""
    url = FORECAST_URL % (round(float(point["lat"]), 1), round(float(point["lon"]), 1))
    req = urllib.request.Request(url, headers={"User-Agent": "kitecam"})
    with closing(urllib.request.urlopen(req, timeout=60)) as r:
        hourly = json.loads(r.read().decode("utf-8"))["hourly"]
    return [(t.replace("T", " ") + ":00", s, g, d) for t, s, g, d in
            zip(hourly["time"], hourly["wind_speed_10m"], hourly["wind_gusts_10m"], hourly["wind_direction_10m"])
            if s is not None]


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
    forecast_at = 0.0
    while True:
        point = wind_config("forecast")
        if point and sun.is_daylight(CONFIG_PATH) and time.time() - forecast_at >= FORECAST_EVERY_S:
            forecast_at = time.time()
            try:
                hours = fetch_forecast(point)
                with closing(sqlite3.connect(WIND_DB, timeout=10)) as conn:
                    conn.executemany("INSERT OR REPLACE INTO forecast (hour, speed_kt, gust_kt, dir_deg, fetched)"
                                     " VALUES (?, ?, ?, ?, ?)", [h + (now_text(),) for h in hours])
                    conn.commit()
            except Exception as e:
                print("forecast not fetched: %r" % e, flush=True)
        cfg = wind_config()
        # Only while it's light (sun.py): nobody kites in the dark.
        if cfg and sun.is_daylight(CONFIG_PATH):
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
    rider_view = request.args.get("view") == "riders"
    review_key = request.args.get("review")
    if review_key == "1":
        review_key = "missed-kites"
    review = REVIEW_FILTERS.get(review_key) if not rider_view else None
    rider_version = model_mtime(RIDER_MODEL_PATH) if rider_view or (review and review[1] == "rider") else None
    show_all = request.args.get("all") == "1"
    # ?sure=1 lists the crops the model is sure are kites (SURE_KITE_P+),
    # newest first, each starting as a kite: a sail it's sure about is its
    # costliest mistake (a public clip) and teaches it the most.
    sure = request.args.get("sure") == "1" and not review and not rider_view
    page = max(0, request.args.get("page", 0, type=int))
    with closing(connect()) as conn:
        if rider_view:
            todo = conn.execute(
                "SELECT id, taken, prev_frame, busy, x, y, w, h, crop,"
                " CASE WHEN rider_model = ? THEN rider_p END AS rider_score"
                " FROM candidates WHERE label IS NULL AND not_rider_at IS NULL"
                " ORDER BY rider_score IS NULL, ABS(rider_score - 0.5), taken DESC, id DESC"
                " LIMIT ? OFFSET ?", (rider_version, PAGE_SIZE + 1, page * PAGE_SIZE)).fetchall()
        elif review:
            label, target, _ = review
            probability, version = ("rider_p", "rider_model") if target == "rider" else ("kite_p", "p_model")
            mtime = rider_version if target == "rider" else model_mtime(finder.MODEL_PATH)
            order = "DESC" if label == NOT_KITE else "ASC"
            eligible = "label = ?"
            params = [mtime, label]
            # A read-only audit can link to one page of specific labels.
            if review_key in ("kites", "riders") and "ids" in request.args:
                ids = request.args["ids"].split(",")
                if len(ids) > PAGE_SIZE or not all(re.fullmatch(r"[0-9]{1,12}", i) for i in ids):
                    abort(400)
                eligible += " AND id IN (" + ",".join("?" for _ in ids) + ")"
                params.extend(map(int, ids))
            if review_key == "missed-riders":
                eligible += " OR (label IS NULL AND not_rider_at IS NOT NULL)"
            todo = conn.execute(
                "SELECT id, taken, prev_frame, busy, x, y, w, h, crop, label,"
                " CASE WHEN %s = ? THEN %s END AS review_score" % (version, probability) +
                " FROM candidates WHERE " + eligible + " ORDER BY review_score IS NULL,"
                " review_score %s, taken DESC, id DESC LIMIT ? OFFSET ?" % order,
                params + [PAGE_SIZE + 1, page * PAGE_SIZE]).fetchall()
        elif sure:
            todo = conn.execute(
                "SELECT id, taken, prev_frame, score, busy, kite_p, changed, x, y, w, h, crop FROM candidates"
                " WHERE label IS NULL AND kite_p >= ? ORDER BY taken DESC, kite_p LIMIT ?",
                (SURE_KITE_P, PAGE_SIZE)).fetchall()
        else:
            # Start with the least certain scores. Unscored crops come
            # after them, with quiet spots first and the newest first.
            todo = conn.execute(
                "SELECT id, taken, prev_frame, score, busy, kite_p, changed, x, y, w, h, crop FROM candidates WHERE "
                + ("label IS NULL" if show_all else QUEUED) +
                " ORDER BY kite_p IS NULL, ABS(kite_p - 0.5), busy, taken DESC, score DESC, id DESC LIMIT ?",
                (PAGE_SIZE,)).fetchall()
        counts = {row[0]: row[1] for row in conn.execute(
            "SELECT IFNULL(label, -1), COUNT(*) FROM candidates GROUP BY label")}
        queued = conn.execute("SELECT COUNT(*) FROM candidates WHERE " + QUEUED).fetchone()[0]
        sure_count = conn.execute("SELECT COUNT(*) FROM candidates WHERE label IS NULL AND kite_p >= ?",
                                  (SURE_KITE_P,)).fetchone()[0]
        days = conn.execute(
            "SELECT substr(taken, 1, 10) AS day, COUNT(*) AS n FROM candidates"
            " WHERE label IS NULL GROUP BY day ORDER BY day DESC").fetchall()
        frames = conn.execute("SELECT COUNT(*), MAX(taken) FROM frames").fetchone()
    more = len(todo) > PAGE_SIZE
    todo = todo[:PAGE_SIZE]
    todo = [dict(c, cx=c["x"] + c["w"] // 2, cy=c["y"] + c["h"] // 2) for c in todo]
    for c in todo:
        previous = taken_at(c["prev_frame"])
        current = datetime.datetime.strptime(c["taken"], "%Y-%m-%d %H:%M:%S")
        age = int((current - previous).total_seconds()) if previous else 0
        c["inset"] = "−1 min" if 55 <= age <= 65 else "−%d s" % age if age > 0 else None
        crop_file = c.get("crop") or ""
        c["loop"] = bool(crop_file) and os.path.exists(loop_path(crop_file))
        c["search"] = crop_file.endswith("_search.png")
        if review:
            c["review_state"] = REVIEW_STATES.get(c["label"], "not-rider")
    for c in todo:
        c["ax"], c["ay"] = around_origin(c["cx"], c["cy"])
    return render_template("label.html", todo=todo, days=days, frames=frames,
                           review=review, page=page, more=more, show_all=show_all, sure=sure,
                           review_key=review_key, review_filters=REVIEW_FILTERS,
                           review_state=REVIEW_STATES[review[0]] if review else None,
                           page_query="view=riders" if rider_view else "review=%s" % review_key,
                           rider_view=rider_view, has_rider_model=rider_version is not None,
                           sure_count=sure_count,
                           queued=queued, hidden=counts.get(-1, 0) - queued,
                           sure_not=SURE_NOT_P, sure_kite=SURE_KITE_P, check_every=CHECK_EVERY,
                           around=AROUND, crop=finder.CUT, frame_w=finder.FRAME_W, frame_h=finder.FRAME_H,
                           kites=counts.get(KITE, 0), riders=counts.get(RIDER, 0), wings=counts.get(WING, 0),
                           not_kites=counts.get(NOT_KITE, 0),
                           unsure=counts.get(UNSURE, 0), unlabelled=counts.get(-1, 0))


@app.route("/crop/<int:cid>.png")
def crop_image(cid):
    row = candidate(cid)
    path = row["prev_crop"] if request.args.get("prev") else row["crop"]
    if not os.path.exists(path):
        abort(404)
    return send_file(path, mimetype="image/png", max_age=86400)


@app.route("/loop/<int:cid>.gif")
def loop_image(cid):
    path = loop_path(candidate(cid)["crop"])
    if not os.path.exists(path):
        abort(404)
    return send_file(path, mimetype="image/gif", max_age=86400)


@app.route("/context/<int:cid>.jpg")
def context_image(cid):
    """A wider view around a candidate, to see where it is."""
    row = candidate(cid)
    frame = finder.load_frame(row["frame"])
    if frame is None:
        abort(404)
    # 640 x 320 shown twice as big on the first view; the narrower lens's
    # pixels are already 2.34x as big, so twice the size, shown as it is.
    w, h = 1280, 640
    x0 = min(max(row["x"] + row["w"] // 2 - w // 2, 0), frame.shape[1] - w)
    y0 = min(max(row["y"] + row["h"] // 2 - h // 2, 0), frame.shape[0] - h)
    view = frame[y0:y0 + h, x0:x0 + w].copy()
    pad = finder.px(6)
    cv2.rectangle(view, (row["x"] - x0 - pad, row["y"] - y0 - pad),
                  (row["x"] - x0 + row["w"] + pad, row["y"] - y0 + row["h"] + pad), (0, 0, 255), 2)
    ok, jpeg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return Response(jpeg.tobytes(), mimetype="image/jpeg")


def around_origin(cx, cy):
    """Top-left of the AROUND view of a candidate centred at (cx, cy)."""
    return (min(max(cx - AROUND // 2, 0), finder.FRAME_W - AROUND),
            min(max(cy - AROUND // 2, 0), finder.FRAME_H - AROUND))


@app.route("/around/<int:cid>.png")
def around_image(cid):
    """The plain pixels around a candidate, for the labelling page's "where"
    view, where a kite that sits off-centre in its crop can be tapped. The
    page draws the boxes."""
    row = candidate(cid)
    frame = finder.load_frame(row["frame"])
    if frame is None:
        abort(404)
    x0, y0 = around_origin(row["x"] + row["w"] // 2, row["y"] + row["h"] // 2)
    ok, png = cv2.imencode(".png", frame[y0:y0 + AROUND, x0:x0 + AROUND])
    return Response(png.tobytes(), mimetype="image/png", headers={"Cache-Control": "max-age=86400"})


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
    draw_areas(view, finder.load_areas(cfg), x0, y0, 2)
    ok, jpeg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return Response(jpeg.tobytes(), mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


def draw_areas(view, areas, x0, y0, thickness):
    """Outline each named area (they may overlap zones and each other)."""
    for a in areas:
        pts = a["polygon"] - [x0, y0]
        if "label" in a:   # the rest of the water: its edges are already drawn
            lx, ly = a["label"][0] - x0 + 6, a["label"][1] - y0 + 6
        else:
            cv2.polylines(view, [pts.astype(np.int32)], True, AREA_BGR, thickness, cv2.LINE_AA)
            lx, ly = int(pts[:, 0].min()) + 6, int(pts[:, 1].max()) + 18
        cv2.putText(view, a["name"], (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.6, AREA_BGR, thickness, cv2.LINE_AA)


def read_only(path):
    return closing(sqlite3.connect("file:%s?mode=ro" % path, uri=True, timeout=10))


def day_bounds(day):
    """Unix times of local midnight at the start and end of day (YYYY-MM-DD)."""
    d = datetime.datetime.strptime(day, "%Y-%m-%d")
    return (time.mktime(d.timetuple()), time.mktime((d + datetime.timedelta(days=1)).timetuple()))


def valid_day(day):
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", day or ""):
        abort(400)
    return day


def wind_band(speed):
    if speed is None:
        return NO_WIND
    for upper, colour, name in WIND_BANDS:
        if speed < upper:
            return colour, name


def load_day(day):
    """Tracks (current water area only), wind readings and zones for one day."""
    start, end = day_bounds(day)
    with open(WATER_PATH) as f:
        cfg = json.load(f)
    zones, area, areas = cfg.get("zones", []), cfg["valid_from"], finder.load_areas(cfg)
    tracks, other_area = [], 0
    if os.path.exists(TRACKS_DB):
        with read_only(TRACKS_DB) as conn:
            # kite_p: the model's average P(kite); NULL from before the model,
            # and in learning mode, where each sighting's P is still in the path.
            has_p = "kite_p" in [r[1] for r in conn.execute("PRAGMA table_info(tracks)")]
            for tid, started, ended, hits, track_area, clip, path, kite_p in conn.execute(
                    "SELECT id, started, ended, hits, area, clip, path, %s FROM tracks"
                    " WHERE started >= ? AND started < ? ORDER BY started"
                    % ("kite_p" if has_p else "NULL"), (start, end)):
                if track_area != area:
                    other_area += 1  # logged before the camera moved
                    continue
                path = json.loads(path)
                if kite_p is None:
                    kite_p = finder.track_p({"path": path})
                if kite_p is not None and kite_p < finder.KITE_P:
                    continue  # the model says not a kite (boats and the like)
                tracks.append({"id": tid, "started": started, "ended": ended, "hits": hits,
                               "clip": clip, "path": path})
    wind = []
    if os.path.exists(WIND_DB):
        with read_only(WIND_DB) as conn:
            for observed, speed, gust, deg, name in conn.execute(
                    "SELECT observed, speed_kt, gust_kt, dir_deg, dir FROM wind"
                    " WHERE substr(observed, 1, 10) = ? ORDER BY observed", (day,)):
                t = time.mktime(time.strptime(observed, "%Y-%m-%d %H:%M:%S"))
                wind.append({"t": t, "observed": observed[11:16], "speed": speed, "gust": gust, "dir": name})
    return start, zones, areas, tracks, other_area, wind


def wind_near(wind, t, within_s=1800):
    best = min(wind, key=lambda w: abs(w["t"] - t), default=None)
    return best if best is not None and abs(best["t"] - t) <= within_s else None


@app.route("/tracks")
def tracks_page():
    days = []
    if os.path.exists(TRACKS_DB):
        with read_only(TRACKS_DB) as conn:
            days = [r[0] for r in conn.execute(
                "SELECT DISTINCT date(started, 'unixepoch', 'localtime') FROM tracks ORDER BY 1 DESC")]
    today = datetime.date.today().isoformat()
    if today not in days:
        days.insert(0, today)
    day = request.args.get("day") or days[0]
    valid_day(day)
    return render_template("tracks.html", day=day, days=days,
                           bands=[(c, n) for _, c, n in WIND_BANDS] + [NO_WIND])


@app.route("/tracks/day.json")
def tracks_day():
    day = valid_day(request.args.get("day"))
    start, zones, areas, tracks, other_area, wind = load_day(day)
    names = [z["name"] for z in zones]
    area_names = [a["name"] for a in areas]
    bins = {}
    rows = []
    for t in tracks:
        pts = t["path"]
        xs = [p[1] + p[3] / 2.0 for p in pts]
        in_zone = [finder.zone_of(x, zones) for x in xs]
        in_areas = [finder.areas_of(x, p[2] + p[4] / 2.0, areas) for x, p in zip(xs, pts)]
        for i, p in enumerate(pts):
            # Each sighting stands for the time until the next one (capped),
            # so a bin's total / BIN_S is the average number of kites seen.
            dt = min(pts[i + 1][0] - p[0], 2.0) if i + 1 < len(pts) else 1.0
            b = bins.setdefault(int((p[0] - start) // BIN_S),
                                {"zones": {}, "areas": {}, "move": 0.0, "move_s": 0.0, "ids": set()})
            if in_zone[i]:
                b["zones"][in_zone[i]] = b["zones"].get(in_zone[i], 0.0) + dt
            for a in in_areas[i]:
                b["areas"][a] = b["areas"].get(a, 0.0) + dt
            b["ids"].add(t["id"])
            if i + 1 < len(pts) and pts[i + 1][0] - p[0] <= 2.0:
                b["move"] += abs(xs[i + 1] - xs[i])
                b["move_s"] += pts[i + 1][0] - p[0]
        secs = max(t["ended"] - t["started"], 1.0)
        w = wind_near(wind, t["started"])
        clip = t["clip"] if t["clip"] and os.path.exists(os.path.join(DATA_DIR, "clips", t["clip"])) else None
        rows.append({"id": t["id"], "start": time.strftime("%H:%M:%S", time.localtime(t["started"])),
                     "seconds": round(t["ended"] - t["started"]), "hits": t["hits"],
                     "zones": {n: round(in_zone.count(n) / float(len(in_zone)), 2) for n in names if n in in_zone},
                     "areas": {a: round(sum(a in ia for ia in in_areas) / float(len(in_areas)), 2)
                               for a in area_names if any(a in ia for ia in in_areas)},
                     "x_from": round(min(xs)), "x_to": round(max(xs)),
                     "speed": round(sum(abs(b - a) for a, b in zip(xs, xs[1:])) / secs, 1),
                     "wind": w and w["speed"], "clip": clip})
    data_s = [k * BIN_S for k in bins] + [w["t"] - start for w in wind]
    from_s = min([7 * 3600] + data_s) // BIN_S * BIN_S
    to_s = -(-max([21 * 3600] + data_s) // BIN_S) * BIN_S
    out_bins = []
    for k in range(int(from_s // BIN_S), int(to_s // BIN_S)):
        b = bins.get(k)
        w = wind_near(wind, start + k * BIN_S + BIN_S / 2, within_s=900)
        out_bins.append({"s": k * BIN_S,
                         "zones": {n: round((b["zones"].get(n, 0.0) if b else 0.0) / BIN_S, 2) for n in names},
                         "areas": {a: round((b["areas"].get(a, 0.0) if b else 0.0) / BIN_S, 2) for a in area_names},
                         "tracks": len(b["ids"]) if b else 0,
                         "speed": round(b["move"] / b["move_s"], 1) if b and b["move_s"] else None,
                         "wind": w and w["speed"], "gust": w and w["gust"]})
    response = jsonify(day=day, from_s=from_s, to_s=to_s, bin_s=BIN_S, zones=names, areas=area_names, bins=out_bins,
                       wind=[{"s": w["t"] - start, "observed": w["observed"], "speed": w["speed"],
                              "gust": w["gust"], "dir": w["dir"]} for w in wind],
                       tracks=list(reversed(rows)), other_area=other_area)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/tracks/map.jpg")
def tracks_map():
    """That day's tracks over a dimmed midday frame, coloured by station wind."""
    day = valid_day(request.args.get("day"))
    start, zones, areas, tracks, other_area, wind = load_day(day)
    # Background: a frame from the current camera position (taken after the
    # water area was set), as close to midday as there is that day.
    with open(WATER_PATH) as f:
        valid_from = datetime.datetime.strptime(json.load(f)["valid_from"], "%Y-%m-%d %H:%M:%S")
    files = [f for f in sorted(glob.glob(os.path.join(SAMPLES_DIR, day, "*.jpg")))
             if (taken_at(f) or valid_from) >= valid_from]
    if files:
        midday = lambda f: abs(int(os.path.basename(f)[:6]) - 130000)
        frame = finder.load_frame(min(files, key=midday))
    else:
        recent = sorted(glob.glob(os.path.join(SAMPLES_DIR, "*", "*.jpg")))[-3:]
        frame = finder.load_frame(recent[0]) if recent else None
    if frame is None:
        abort(404)
    with open(WATER_PATH) as f:
        poly = np.array(json.load(f)["polygon"], np.int32)
    x, y, w, h = cv2.boundingRect(poly)
    x0, y0 = max(0, x - 120), max(0, y - 80)
    x1, y1 = min(frame.shape[1], x + w + 120), min(frame.shape[0], y + h + 80)
    grey = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    view = cv2.cvtColor((grey * 0.45).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    bgr = lambda hexc: tuple(int(hexc[i:i + 2], 16) for i in (5, 3, 1))
    muted = bgr("#898781")
    cv2.polylines(view, [poly - [x0, y0]], True, muted, 1, cv2.LINE_AA)
    for z in zones:
        zx = z["from_x"] - x0
        if 0 < zx < view.shape[1]:
            for yy in range(y - y0, y + h - y0, 10):
                cv2.line(view, (zx, yy), (zx, yy + 5), muted, 1)
        lx = max(z["from_x"], x) - x0 + 6
        if lx < view.shape[1] - 60:
            cv2.putText(view, z["name"], (lx, y - y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, bgr("#c3c2b7"), 1, cv2.LINE_AA)
    draw_areas(view, areas, x0, y0, 1)
    for t in tracks:
        reading = wind_near(wind, t["started"])
        colour = bgr(wind_band(reading and reading["speed"])[0])
        pts = np.array([[int(p[1] + p[3] / 2) - x0, int(p[2] + p[4] / 2) - y0] for p in t["path"]], np.int32)
        if len(pts) > 1:
            cv2.polylines(view, [pts], False, colour, 2, cv2.LINE_AA)
        cv2.circle(view, tuple(int(v) for v in pts[-1]), 3, colour, -1, cv2.LINE_AA)
    ok, jpeg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return Response(jpeg.tobytes(), mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@app.route("/label", methods=["POST"])
def save_labels():
    data = request.get_json(force=True)
    stamp = now_text()
    if data.get("riders_only") is True:
        updates = [(label, stamp, int(cid))
                   for key, label in (("rider", RIDER), ("unsure", UNSURE))
                   for cid in data.get(key, [])]
        skipped = [(stamp, int(cid)) for cid in data.get("not_rider", [])]
        with db_lock, closing(connect()) as conn:
            pending = " WHERE id = ? AND label IS NULL AND not_rider_at IS NULL"
            saved = conn.executemany("UPDATE candidates SET label = ?, labelled_at = ?" + pending,
                                     updates).rowcount
            saved += conn.executemany("UPDATE candidates SET not_rider_at = ?" + pending,
                                      skipped).rowcount
            conn.commit()
        return jsonify(saved=saved)
    updates = [(value, stamp, int(cid))
               for key, value in (("kite", KITE), ("rider", RIDER), ("wing", WING), ("unsure", UNSURE),
                                  ("not", NOT_KITE))
               for cid in data.get(key, [])]
    implicit_not = data.get("implicit_not") is True
    cleared = [(int(cid),) for cid in data.get("clear_not_rider", [])]
    with db_lock, closing(connect()) as conn:
        saved = conn.executemany(
            "UPDATE candidates SET label = ?, labelled_at = ? WHERE id = ? AND (NOT ? OR label IS NULL)",
            [(value, stamp, cid, implicit_not and value == NOT_KITE) for value, stamp, cid in updates]).rowcount
        saved += conn.executemany(
            "UPDATE candidates SET not_rider_at = NULL WHERE id = ? AND label IS NULL AND not_rider_at IS NOT NULL",
            cleared).rowcount
        conn.commit()
    return jsonify(saved=saved)


def recent_samples(n):
    """The newest n samples, oldest first, leaving out one still being written."""
    days = sorted(d for d in os.listdir(SAMPLES_DIR) if re.match(r"^\d{4}-\d{2}-\d{2}$", d))[-2:]
    files = sorted(f for d in days for f in glob.glob(os.path.join(SAMPLES_DIR, d, "*.jpg")))
    return [f for f in files if time.time() - os.path.getmtime(f) >= 10][-n:]


def band_origin(path):
    """Where a sample's top-left pixel sits in the full frame."""
    m = finder.BAND_NAME.search(path)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


@app.route("/add")
def add_page():
    """A recent sample at full size: click a kite the finder missed."""
    files = recent_samples(ADD_SAMPLES)
    if not files:
        abort(404)
    back = min(max(0, request.args.get("back", 0, type=int)), len(files) - 1)
    path = files[-1 - back]
    x0, y0 = band_origin(path)
    with closing(connect()) as conn:
        marks = conn.execute("SELECT id, x, y, w, h, label, added FROM candidates WHERE frame = ?",
                             (path,)).fetchall()
    taken = taken_at(path)
    with open(WATER_PATH) as f:
        water_box = cv2.boundingRect(np.array(json.load(f)["polygon"], np.int32))
    return render_template("add.html", sample=os.path.relpath(path, SAMPLES_DIR), x0=x0, y0=y0,
                           rider_view=request.args.get("view") == "riders",
                           water_box=[int(v) for v in water_box],
                           taken=taken.strftime("%Y-%m-%d %H:%M:%S"),
                           minutes_ago=int((datetime.datetime.now() - taken).total_seconds() // 60),
                           back=back, oldest=len(files) - 1, marks=[dict(m) for m in marks])


@app.route("/sample/<day>/<name>")
def sample_image(day, name):
    rel = day + "/" + name
    path = os.path.join(SAMPLES_DIR, rel)
    if not SAMPLE_NAME.match(rel) or not os.path.exists(path):
        abort(404)
    return send_file(path, mimetype="image/jpeg", max_age=3600)


@app.route("/add", methods=["POST"])
def add_kite():
    """Save the spot clicked on a sample (full-frame x, y) with its label,
    like a labelled candidate. A click on a candidate the finder already has
    relabels that one. The sample is named, or, from the labelling page's
    "where" view, given as the candidate it was found on ("of": its id)."""
    data = request.get_json(force=True) or {}
    label = {"kite": KITE, "rider": RIDER, "wing": WING, "unsure": UNSURE}.get(data.get("label"))
    prev_path = None
    if data.get("of") is not None:
        try:
            row = candidate(int(data["of"]))
        except (TypeError, ValueError):
            abort(400)
        path, prev_path = row["frame"], row["prev_frame"]
    else:
        rel = str(data.get("sample", ""))
        if not SAMPLE_NAME.match(rel):
            abort(400)
        path = os.path.join(SAMPLES_DIR, rel)
    if label is None or not os.path.exists(path):
        abort(400)
    try:
        cx, cy = int(data["x"]), int(data["y"])
    except (KeyError, TypeError, ValueError):
        abort(400)
    frame = finder.load_frame(path)
    taken = taken_at(path)
    if frame is None or taken is None or not (0 <= cx < frame.shape[1] and 0 <= cy < frame.shape[0]):
        abort(400)

    # "Save centred" promises the previewed cut, even for a one-pixel
    # correction. Keep proximity snapping for the standalone Add page.
    snap = 0 if data.get("of") is not None else ADD_SNAP_PX
    with db_lock, closing(connect()) as conn:
        near = conn.execute(
            "SELECT id FROM candidates WHERE frame = ? AND ABS(x + w / 2 - ?) <= ? AND ABS(y + h / 2 - ?) <= ?"
            " AND (label IS NULL OR label IN (?, ?, ?) OR (x + w / 2 = ? AND y + h / 2 = ?))"
            " ORDER BY (x + w / 2 - ?) * (x + w / 2 - ?) + (y + h / 2 - ?) * (y + h / 2 - ?) LIMIT 1",
            (path, cx, snap, cy, snap, NOT_KITE, UNSURE, label, cx, cy, cx, cx, cy, cy)).fetchone()
        if near is not None:
            conn.execute("UPDATE candidates SET label = ?, labelled_at = ? WHERE id = ?",
                         (label, now_text(), near["id"]))
            conn.commit()
            return jsonify(id=near["id"], relabelled=True)

    # The sample before it, for the "a minute earlier" inset: the one the
    # finder compared it with, when it came from a candidate.
    if prev_path is None:
        samples = sorted(glob.glob(os.path.join(SAMPLES_DIR, "*", "*.jpg")))
        i = samples.index(path) if path in samples else 0
        prev_path = samples[i - 1] if i > 0 else path
    before = finder.load_frame(prev_path)
    if before is None:
        prev_path, before = path, frame
    # How much it stands out to the finder, for the record (white kites score low).
    win_x, win_y = max(cx - 32, 0), max(cy - 32, 0)
    standout = finder.standout(frame[win_y:cy + 32, win_x:cx + 32])
    lx, ly = cx - win_x, cy - win_y
    score = round(float(standout[max(ly - 3, 0):ly + 4, max(lx - 3, 0):lx + 4].max()), 2)

    stem = os.path.join(CROPS_DIR, taken.strftime("%Y-%m-%d"), "%s_%d_%d_added" % (taken.strftime("%H%M%S"), cx, cy))
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    cv2.imwrite(stem + ".png", finder.crop(frame, cx, cy))
    cv2.imwrite(stem + "_prev.png", finder.crop(before, cx, cy))
    half = ADD_BOX // 2
    with db_lock, closing(connect()) as conn:
        cid = conn.execute(
            "INSERT INTO candidates (frame, prev_frame, taken, x, y, w, h, area, score, busy, crop, prev_crop,"
            " label, labelled_at, added) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, 1)",
            (path, prev_path, taken.strftime("%Y-%m-%d %H:%M:%S"), cx - half, cy - half, ADD_BOX, ADD_BOX,
             ADD_BOX * ADD_BOX, score, stem + ".png", stem + "_prev.png", label, now_text())).lastrowid
        conn.commit()
    return jsonify(id=cid, relabelled=False, score=score)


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
        migrate(conn)
    scanner_thread = threading.Thread(target=scan_forever, daemon=True)
    scanner_thread.start()
    threading.Thread(target=poll_wind_forever, daemon=True).start()
    # "Kiters on the water" through ntfy, when config.json has an ntfy topic.
    threading.Thread(target=notify.run_forever, args=(CONFIG_PATH, TRACKS_DB, os.path.join(DATA_DIR, "ntfy.json")),
                     daemon=True).start()
    # A private alert when the camera stops in daylight, when config.json's ntfy has an alert_topic.
    threading.Thread(target=camwatch.run_forever, args=(CONFIG_PATH, SAMPLES_DIR, os.path.join(DATA_DIR, "camwatch.json")),
                     daemon=True).start()
    # How many kites are out, to Bora's page for the spot, when config.json has a bora token and spot.
    threading.Thread(target=bora.run_forever, args=(CONFIG_PATH, TRACKS_DB), daemon=True).start()
    app.run("0.0.0.0", port=PORT)
