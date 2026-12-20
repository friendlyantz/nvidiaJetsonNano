#!/usr/bin/python3

import bisect
import collections
import cv2
import ipaddress
import json
import math
import os
import re
import shutil
import time
import datetime
import signal
import sqlite3
import sys
import threading
import traceback
import pdb
import numpy as np
from PIL import Image, ImageDraw
from flask import Response, Flask, abort, jsonify, redirect, render_template, request, send_from_directory

# The kite finder lives in ../kitecam, shared with the labelling service.
KITECAM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kitecam")
sys.path.insert(0, KITECAM_DIR)
import finder
import notify
import sun

# Latest frame as JPEG bytes, encoded once and shared by every viewer.
# frame_id goes up on each new camera frame, so each viewer is sent a frame
# exactly once instead of re-sending the same one in a tight loop.
latest_jpeg = None
frame_id = 0
frame_ready = threading.Condition()

# Set on SIGTERM/SIGINT so the capture loop can release the camera.
stop_requested = threading.Event()

# How long browsers and Cloudflare may cache /latest.jpg. The /live page
# refreshes on the same interval.
SNAPSHOT_MAX_AGE_S = 3
# The recent-kiters list is shared the same way, in 30 s slots.
RECENT_EVERY_S = 30
# How long Cloudflare may keep the page itself (only with a Cache Rule for
# the page in the dashboard; it doesn't cache HTML on its own).
PAGE_MAX_AGE_S = 30

# The camera sleeps from dusk to first light (sun.CAMERA_ELEVATION, so it's
# up for early sessions) while the server keeps running: the page stays up
# with the last picture, marked as sleeping, and the recent kite clips.


# GStreamer Pipeline to access the Raspberry Pi camera
# Full sensor (mode 0) at ~2 fps: small, distant kites need every pixel, and
# a low frame rate keeps the CPU colour conversion of 8 MP frames cheap.
# flip 0 = no rotation; the camera is mounted upright on the balcony.
CAPTURE_W, CAPTURE_H = 3264, 2464
flip=0
# Auto-exposure meters the whole sensor, which is mostly the dark window
# frame and room around the view, so it overexposes the bay (sky clipped
# white, and in the morning most of the water too). This shifts its target
# down, in stops (-2..2). The room is lit by the same daylight, so a fixed
# offset holds through the day. JetPack 4.4 has no aeregion to meter the bay.
# -1 since the narrower lens (13 Dec 2026): the window frame is a smaller part
# of its picture, and at -2 the water came out at about half its old level.
# 0 since 15 Dec 2026 (the picture looked dark): at -1 the band's median luma
# was 77-95 at midday and 55-70 in the evening, its brightest 0.5% at most
# ~160-207, nothing clipped. A stop up brings midday to ~120; on a sunny
# afternoon the brightest glints and white sails may clip. The kite model
# learned from -1 crops (finder.prep takes out the overall level, not contrast),
# so watch detection for a day or two.
EXPOSURE_EV = 0
GSTREAMER_PIPELINE = ('nvarguscamerasrc sensor-mode=0 exposurecompensation=%s ! video/x-raw(memory:NVMM), width=%d, height=%d, format=(string)NV12, framerate=2/1 ! nvvidconv flip-method=%d ! video/x-raw, format=(string)BGRx ! videoconvert ! video/x-raw, format=(string)BGR ! appsink wait-on-eos=false max-buffers=1 drop=True'
    % (EXPOSURE_EV, CAPTURE_W, CAPTURE_H, flip))
# The narrower lens fitted on 13 Dec 2026 sits turned ROTATE_DEG clockwise
# (the far shore slopes down to the right). Each frame is turned back about
# the sensor's centre before anything else sees it, so the water area, the
# samples, the video and both views are level; the corners it turns in from
# outside the sensor are black. ~160 ms a frame on the CPU. 0 once the
# camera itself is level.
ROTATE_DEG = 16.9
LEVEL = (cv2.getRotationMatrix2D((CAPTURE_W / 2.0, CAPTURE_H / 2.0), ROTATE_DEG, 1.0)
         if ROTATE_DEG else None)

# Public view, in pixels of the levelled frame: the bay as seen through the
# window, from just left of the pier's end, past the chimneys, to the right
# edge of the picture. The bottom stops above the neighbour's rooftop
# terrace (people sit there); the extra sky at the top keeps the text
# overlays off the water. The narrower lens shows it 2.34x as big as the
# first one did, so it's shrunk to PUBLIC_W x PUBLIC_H (PUBLIC_SCALE):
# about the old view's span, size and bytes. Redo after moving the camera.
# Re-aimed at 14:47 on 13 Dec: the picture moved 50 px right and 165 px up,
# so the crop moved up with it, but only as far as the black corner top
# right allows (its top right corner must have picture).
CROP_H = slice(782, 1593)
CROP_W = slice(175, 3197)
PUBLIC_W, PUBLIC_H = 1360, 365
PUBLIC_SCALE = PUBLIC_W / float(CROP_W.stop - CROP_W.start)
# Blurred in the public view (levelled-frame x0, y0, x1, y1): right of the
# chimneys, below the roofline, where the neighbour's terrace heaters and
# building are. The beach and water above it stay sharp.
PRIVATE = [(3095, 1176, 3197, 1593)]

# Clean frames (no overlays) for the labelling service, once a minute. They
# stay on the Jetson: not public and not in git. Only a band around the water
# area is kept (finder.band, ~150-250 KB); one full frame (~1.4 MB) an hour
# is kept for redrawing the area or reframing after the camera moves.
SAMPLES_DIR = os.environ.get("KITECAM_SAMPLES_DIR", "/srv/kitecam/samples")
SAMPLE_INTERVAL_S = 60
SAMPLE_FULL_EVERY_S = 3600
last_full_sample = 0.0
# With each band sample, for the labelling page (kitecam/labeler.py):
# - the search model's spots at that moment, in HHMMSS_band_X_Y.spots.json
#   beside it, so the spots only it finds reach the labelling queue too;
# - the next few seconds of the band (BURST_FRAMES camera frames, ~0.5 s
#   apart, stacked into one JPEG of the same name under BURSTS_DIR), so each
#   candidate plays as a short loop and what moves shows. ~1.5 MB a minute,
#   kept BURST_KEEP_DAYS days, outside the samples (mise run sync skips them).
BURSTS_DIR = os.environ.get("KITECAM_BURSTS_DIR", "/srv/kitecam/bursts")
BURST_FRAMES = 8
BURST_KEEP_DAYS = 3

# All-day video of the same band (rounded up to whole 16 px blocks), raw: no
# text, boxes or blur. It's for replaying whole days through the detector and
# for training. Daylight only, like the samples; it stays on the Jetson
# (`mise run video DAY` copies a day to the laptop; `mise run sync` doesn't).
# Hardware H.265 at a constant quality (VIDEO_QP: lower is sharper and
# bigger). On 7 Dec's 1,222 labelled kites, QP 15 changed the model's P about
# as much as JPEG q90 does (QP 24 lost 4x as many kites); ~1.7 Mbit/s, ~12 GB a
# day. One file an hour, VIDEO_DIR/YYYY-MM-DD/HHMMSS_band_X_Y.h265, with a
# .txt beside it holding each frame's Unix time (the camera's ~2 fps varies).
# Bare H.265 rather than a container, so whatever was written before a crash
# still plays. The oldest days go first to stay under VIDEO_KEEP_GB and above
# VIDEO_MIN_FREE_GB free. On the narrower lens (13 Dec 2026) a day is ~20 GB.
# "video": false in config.json turns it off (CONFIG_CHECK_S).
# The colour conversion is on the CPU (videoconvert, ~20 ms a frame):
# nvvidconv's own BGRx to I420 is full range, which decoders read as limited
# range, stretching the contrast and clipping the bright sky and skyline.
VIDEO_DIR = os.environ.get("KITECAM_VIDEO_DIR", "/srv/kitecam/video")
VIDEO_QP = 15
VIDEO_KEEP_GB = 80
VIDEO_MIN_FREE_GB = 30
VIDEO_RETRY_S = 600
VIDEO_PIPELINE = ("appsrc ! video/x-raw, format=BGR ! videoconvert ! video/x-raw, format=I420 ! "
                  "nvvidconv ! video/x-raw(memory:NVMM), format=I420 ! "
                  "nvv4l2h265enc ratecontrol-enable=0 quant-i-frames=%d quant-p-frames=%d preset-level=4 "
                  "iframeinterval=60 insert-sps-pps=1 ! h265parse ! filesink location=%s")

# Live kite detection on the raw frame, on every camera frame (two a second).
# Confirmed kites get a box in the public view (PUBLIC_KITE_BOXES); the
# LAN-only /preview page also shows the maybes and the search area.
LIVE_CHECK_S = 0.5
# The GPU proposes spots. Keep the CPU rules available if the engine fails.
# LIVE_SEARCH_ONLY = False combines the finders, LIVE_SEARCH = False uses CPU rules.
LIVE_SEARCH = True
LIVE_SEARCH_ONLY = True
PUBLIC_KITE_BOXES = True
# Learning mode, for the days after the view changes (a new lens) until the
# models are retrained for it: "learning": true in config.json. Detection,
# recording and the labelling queue go on, but nothing goes public: no
# boxes on the public view, no clips, and tracks are logged with kite_p
# NULL, so the alerts, Bora and the public kite strip (which only count
# kite_p >= 0.7) leave them out, also after learning mode ends. Each
# sighting's P stays in the path, for checking the model later.
# "video": false in config.json stops the all-day video (VIDEO_DIR), true or
# leaving it out records it. Both are read every CONFIG_CHECK_S, so switching
# needs no restart.
CONFIG_CHECK_S = 30
config_flags = {"read": 0.0, "learning": False, "video": True}
# Auto-exposure takes about a minute to settle after the camera starts.
# Comparing against a washed-out frame from then makes everything look new.
LIVE_SETTLE_S = 60
WATER_PATH = os.path.join(KITECAM_DIR, "water.json")
# Location for sunrise/sunset (and the wind station), on the Jetson only.
CONFIG_PATH = os.environ.get("KITECAM_CONFIG", "/srv/kitecam/config.json")
# The newest full-sensor frame and its public view, set together so the
# detector never pairs a frame with the next one's view.
latest_frames = None
latest_view = None   # newest public view (cropped, with text), before JPEG
latest_spots = None  # (search time, spots, exact levelled frame searched)
SPOTS_MAX_AGE_S = 3.0  # saved with a band sample only if this fresh
camera_started = None
live_state = {"ready": False, "checked": 0.0, "kites": [], "maybe": [], "area": None}

# A short looping GIF of each kite seen in at least CLIP_MIN_HITS checks, cut
# from the public view. The newest few show on the public page; each file
# never changes, so Cloudflare caches it for good. Each clip
# is deleted after CLIP_KEEP_S (and never more than CLIP_KEEP are kept).
CLIPS_DIR = os.environ.get("KITECAM_CLIPS_DIR", "/srv/kitecam/data/clips")
CLIP_MIN_HITS = 4
# ... over at least this long: 4 checks spanned 3 s at one check a second.
CLIP_MIN_S = 3.0
# Clips stay public for days, so they need more certainty than a live box
# (finder.KITE_P): a paddleboard at 0.55 made one on the first day.
# 0.9 for now (15 Dec 2026): a sailing school's striped dinghies and white
# sails in the moored fleet made 12 clips at 0.71-0.89 with model r9, whose
# kite clips mostly score 0.9+. Back to 0.7 once a model trained on them is live.
CLIP_MIN_P = 0.9
CLIP_MAX_FRAMES = 20   # 10 s of checks, played at double speed
CLIP_COLOURS = 64
# A week, so "Recent kiters" still has something during a flat spell. With
# the model, only confident kites get clips: tens a day at most.
CLIP_KEEP_S = 7 * 24 * 3600
CLIP_KEEP = 1000
CLIP_PRUNE_EVERY_S = 600
# One kite is often followed as several tracks in a row (lost behind a palm,
# in glare), and each could make a clip: 1,607 in one busy evening, which
# pushed the whole week out of CLIP_KEEP. A track that starts within
# CLIP_CHAIN_S and CLIP_CHAIN_PX of where a clipped track ended counts as
# the same kite, and gets no clip of its own within CLIP_SAME_KITE_S.
CLIP_CHAIN_S = 30
CLIP_CHAIN_PX = finder.px(200)
CLIP_SAME_KITE_S = 180
RECENT_SHOWN = 3
clips_lock = threading.Lock()

# The "Kites out" strip on the public page: the most kites out at once in
# each STRIP_BIN_S, yesterday and today, first light to dusk, sent with the
# recent clips.
STRIP_BIN_S = 600
strip_cache = {"slot": None, "value": None}
camera_days = {}  # "YYYY-MM-DD": (first light, dusk)

# Every track seen in 2+ checks, for working out the spot's conditions: where
# kiters ride, how fast, whether they jump. Path points are
# [time, x, y, w, h, score, p] in full-sensor pixels, p being the model's
# P(kite) for that sighting (absent without a model); kite_p is the track's
# average, and tracks under finder.KITE_P are what the model turned down
# (boats and the like), kept for checking it. Tracks from before the model,
# or logged in learning mode, have kite_p NULL. area is the water.json
# valid_from the coordinates belong to. A few KB per track.
TRACKS_DB = os.environ.get("KITECAM_TRACKS_DB", "/srv/kitecam/data/tracks.db")
# Tracks the model gives less than this aren't logged. The live finder (what
# changed) makes about 90 tracks a minute, 98% of them under 0.2: glare,
# palms, waves, nothing worth checking for missed kites.
LOG_MIN_P = 0.2
# Latest wind from the nearby station, saved by the labelling service.
WIND_DB = os.environ.get("KITECAM_WIND_DB", "/srv/kitecam/data/wind.db")
TIDE_POINTS = os.environ.get("KITECAM_TIDE_POINTS", "/srv/kitecam/data/tides.json")
wind_cache = {"read": 0.0, "value": None}
TRACKS_SCHEMA = """
CREATE TABLE IF NOT EXISTS tracks (
    id INTEGER PRIMARY KEY,
    started REAL NOT NULL,
    ended REAL NOT NULL,
    hits INTEGER NOT NULL,
    area TEXT NOT NULL,
    clip TEXT,
    path TEXT NOT NULL,
    kite_p REAL
);
CREATE INDEX IF NOT EXISTS tracks_started ON tracks (started);
"""

def open_tracks_db():
    db = sqlite3.connect(TRACKS_DB, timeout=10)
    db.executescript(TRACKS_SCHEMA)
    if "kite_p" not in [r[1] for r in db.execute("PRAGMA table_info(tracks)")]:
        db.execute("ALTER TABLE tracks ADD COLUMN kite_p REAL")  # tables from before the model
        db.commit()
    return db

# Create the Flask object for the application
app = Flask(__name__)

def camera_awake():
    return sun.is_daylight(CONFIG_PATH, above=sun.CAMERA_ELEVATION)

def captureFrames():
    """Run the camera while there's light, sleep in between, until stopped."""
    while not stop_requested.is_set():
        if not camera_awake():
            publish_frame(sleeping_view())
            print("camera sleeping until first light", flush=True)
            while not camera_awake() and not stop_requested.wait(30):
                pass
            continue
        try:
            frames = runCamera()
        except Exception:
            traceback.print_exc()
            frames = 0
        if not stop_requested.is_set() and camera_awake():
            # The camera stopped or never started (frames == 0, e.g. a stuck
            # nvargus-daemon): try again in a minute rather than in a loop.
            print("camera stopped after %d frames, retrying in 60 s" % frames, flush=True)
            stop_requested.wait(60)

def sleeping_view():
    """The last daylight view, dimmed (its timestamp says when it was taken),
    with a note; plain black if there's none yet."""
    if latest_view is not None:
        view = (latest_view * 0.4).astype(np.uint8)
    else:
        view = np.zeros((PUBLIC_H, PUBLIC_W, 3), np.uint8)
    wake = sun.next_light(CONFIG_PATH, sun.CAMERA_ELEVATION)
    text = "Camera sleeping until " + (datetime.datetime.fromtimestamp(wake).strftime("%H:%M") if wake else "first light")
    fnt = cv2.FONT_HERSHEY_DUPLEX
    (w, h), _ = cv2.getTextSize(text, fnt, 1.4, 2)
    org = ((view.shape[1] - w) // 2, (view.shape[0] + h) // 2)
    cv2.putText(view, text, org, fnt, 1.4, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(view, text, org, fnt, 1.4, (255, 255, 255), 2, cv2.LINE_AA)
    return view

def runCamera():
    """Open the camera and publish frames until it gets dark, a stop is
    requested or the camera fails; always release it. Returns frames read."""
    global latest_frames, latest_view, camera_started
    # Video capturing from OpenCV
    video_capture = cv2.VideoCapture(GSTREAMER_PIPELINE, cv2.CAP_GSTREAMER)
    frames = 0
    try:
        frames = cameraLoop(video_capture)
    finally:
        # Releasing matters: a process that dies holding the camera leaves
        # nvargus-daemon stuck ("Failed to create CameraProvider").
        video_capture.release()
        # After the camera: if ending the video ever hung, the camera would
        # already be free.
        recorder.stop()
        latest_frames = None   # the detector waits for new frames...
        camera_started = None  # ...and for auto-exposure to settle again
        print("camera released", flush=True)
    return frames

def cameraLoop(video_capture):
    global latest_frames, latest_view, camera_started
    frames = 0
    # First sample after one interval: frames are washed out for about a
    # minute after start while auto-exposure settles.
    last_sample = time.time()
    burst = None  # (path, band box, frames): the seconds after a sample, being collected
    while video_capture.isOpened() and not stop_requested.is_set() and camera_awake():
        return_key, raw = video_capture.read()
        if not return_key:
            break
        raw = level(raw)
        frames += 1
        if camera_started is None:
            camera_started = time.time()

        if sun.is_daylight(CONFIG_PATH) and config_flag("video"):
            recorder.write(raw, time.time())
        else:
            recorder.stop()

        if burst is not None:
            x0, y0, x1, y1 = burst[1]
            burst[2].append(raw[y0:y1, x0:x1].copy())
            if len(burst[2]) >= BURST_FRAMES:
                # Written off the camera thread: the JPEG takes ~0.2 s.
                threading.Thread(target=save_burst, args=(burst[0], burst[2]), daemon=True).start()
                burst = None
        if time.time() - last_sample >= SAMPLE_INTERVAL_S:
            # No training frames after dark: there's nothing to see.
            if sun.is_daylight(CONFIG_PATH):
                band = save_sample(raw)
                if band is not None:
                    day, stem, box, first = band
                    burst = (os.path.join(BURSTS_DIR, day, stem + ".jpg"), box, [first])
            last_sample = time.time()

        frame = crop(raw)
        watermark(frame)
        latest_view = frame
        latest_frames = (raw, frame)
        # While kites are boxed, the detector publishes the frames it checked
        # (publish_boxed): boxes drawn on this newer frame would be from a
        # frame a second or two older, off a moving kite by up to ~50 px.
        if not public_boxes(live_state):
            publish_frame(frame)

        key = cv2.waitKey(30) & 0xff
        if key == 27:
            break
    return frames


def make_search():
    """The GPU search model, or None (the rules alone)."""
    if not LIVE_SEARCH:
        return None
    try:
        import search
        with open(WATER_PATH) as f:
            x0, y0, _, _ = finder.band(json.load(f)["polygon"])
        s = search.Search((x0, y0), scale=finder.VIEW_SCALE)
        print("search model: %s, band %dx%d at %d,%d, proposals: %s" %
              (search.ENGINE_PATH, s.w, s.h, x0, y0, "GPU only" if LIVE_SEARCH_ONLY else "GPU + CPU"),
              flush=True)
        return s
    except Exception as e:
        print("search model off: %s" % e, flush=True)
        return None


def detectKites():
    global live_state, latest_spots
    detector = None
    views = collections.deque(maxlen=80)  # (time, public view) for clips
    chains = []  # [ended, x, y, clipped at]: recent clipped kites, for CLIP_SAME_KITE_S
    pruned = 0
    checked, last_frames = 0.0, None
    os.makedirs(os.path.dirname(TRACKS_DB), exist_ok=True)
    db = open_tracks_db()
    # Each check starts LIVE_CHECK_S after the last one started (not after it
    # ended), and only on a new camera frame.
    while not stop_requested.wait(max(0.02, LIVE_CHECK_S - (time.time() - checked))):
        if time.time() - pruned >= CLIP_PRUNE_EVERY_S:
            pruned = time.time()
            prune_clips(pruned)
        frames, started = latest_frames, camera_started
        if frames is not None and frames is last_frames:
            continue
        checked, last_frames = time.time(), frames
        if frames is None:
            # Camera asleep (or starting): start afresh when it's back, so
            # the morning is never compared with last night's frames.
            detector = None
            views.clear()
            continue
        if started is None or time.time() - started < LIVE_SETTLE_S:
            continue
        if not sun.is_daylight(CONFIG_PATH):
            # Paused after sunset. Start a fresh detector at first light, so
            # it never compares the morning with last night's frames.
            if detector is not None or not live_state.get("dark"):
                detector = None
                views.clear()
                live_state = {"ready": False, "checked": time.time(), "kites": [], "maybe": [],
                              "area": None, "zones": [], "dark": True}
            continue
        if detector is None:
            detector = finder.LiveDetector(WATER_PATH, model_path=finder.MODEL_PATH, search=make_search(),
                                           search_only=LIVE_SEARCH_ONLY)
        try:
            raw, view = frames
            now = time.time()
            ready = detector.update(raw, now)
            last = detector.search.last if detector.search is not None else None
            # A throttled search retains its previous result. Never attach
            # those coordinates to the new frame.
            if last is None:
                latest_spots = None
            elif last[0] == now:
                latest_spots = (now, last[1], raw)
            views.append((now, view))
            live_state = {"ready": ready, "checked": time.time(), "kites": detector.kites(),
                          "maybe": detector.maybe(), "area": detector.water.polygon,
                          "zones": detector.water.zones, "areas": detector.water.areas,
                          "view": view}
            publish_boxed(live_state)
            for track in detector.ended:
                p = finder.track_p(track)
                if track["hits"] < 2 or (p is not None and p < LOG_MIN_P):
                    continue
                clip = None
                learn = learning()
                if (not learn and track["hits"] >= CLIP_MIN_HITS and track["path"][-1][0] - track["path"][0][0] >= CLIP_MIN_S
                        and finder.is_kite(track, CLIP_MIN_P) and path_in_view(track)
                        and finder.moved(track["path"]) >= finder.MIN_MOVE_PX  # not a mast
                        and not same_kite_clipped(chains, track)):
                    clip = save_clip(track, list(views))
                log_track(db, track, clip, detector.water, learn)
        except Exception:
            traceback.print_exc()
            stop_requested.wait(60)  # retry, without flooding the log

def same_kite_clipped(chains, track):
    """True if this track looks like a kite clipped less than CLIP_SAME_KITE_S
    ago (it starts near where one of its tracks ended). Updates chains:
    the track becomes the newest end of its kite, clipped now if not."""
    first, last = track["path"][0], track["path"][-1]
    sx, sy = first[1] + first[3] / 2.0, first[2] + first[4] / 2.0
    chains[:] = [c for c in chains if last[0] - c[0] <= CLIP_SAME_KITE_S + CLIP_CHAIN_S]
    end = [last[0], last[1] + last[3] / 2.0, last[2] + last[4] / 2.0]
    for c in chains:
        if 0 <= first[0] - c[0] <= CLIP_CHAIN_S and abs(sx - c[1]) <= CLIP_CHAIN_PX and abs(sy - c[2]) <= CLIP_CHAIN_PX:
            c[:3] = end
            if last[0] - c[3] < CLIP_SAME_KITE_S:
                return True
            c[3] = last[0]
            return False
    chains.append(end + [last[0]])
    return False

def log_track(db, track, clip, water, learn=False):
    """learn: in learning mode, kite_p is left NULL (see CONFIG_CHECK_S)."""
    path = [[round(p[0], 1)] + [int(v) for v in p[1:5]] + [round(v, 2) for v in p[5:]] for p in track["path"]]
    db.execute("INSERT INTO tracks (started, ended, hits, area, clip, path, kite_p)"
               " VALUES (?, ?, ?, ?, ?, ?, ?)",
               (path[0][0], path[-1][0], track["hits"], water.valid_from.strftime("%Y-%m-%d %H:%M:%S"),
                clip, json.dumps(path), None if learn else finder.track_p(track)))
    db.commit()

def load_clips():
    try:
        with open(os.path.join(CLIPS_DIR, "index.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return []

recent_clips = load_clips()  # newest first

def prune_clips(now):
    """Delete clips older than CLIP_KEEP_S or beyond the newest CLIP_KEEP,
    and save the index of the rest."""
    global recent_clips
    with clips_lock:
        keep = [c for c in recent_clips if c["at"] >= now - CLIP_KEEP_S][:CLIP_KEEP]
        kept_files = {c["file"] for c in keep}
        for old in recent_clips:
            if old["file"] in kept_files:
                continue
            path = os.path.join(CLIPS_DIR, old["file"])
            for remove in (os.remove, lambda p: os.rmdir(os.path.dirname(p))):
                try:
                    remove(path)  # the folder goes only once it's empty
                except OSError:
                    pass
        recent_clips = keep
        if not os.path.isdir(CLIPS_DIR):
            return
        tmp = os.path.join(CLIPS_DIR, "index.json.tmp")
        with open(tmp, "w") as f:
            json.dump(recent_clips, f)
        os.replace(tmp, os.path.join(CLIPS_DIR, "index.json"))

def save_clip(track, views):
    """A looping GIF of one kite's track, cut from the public view."""
    global recent_clips
    path = track["path"]
    frames = [(t, v) for t, v in views if v is not None and path[0][0] - 1 <= t <= path[-1][0] + 1]
    frames = frames[-CLIP_MAX_FRAMES:]
    if len(frames) < 3:
        return None
    # One fixed window around the path while these frames were taken, so
    # the kite moves across it. A long track can range wider than a window.
    shown = [p for p in path if frames[0][0] - 1.5 <= p[0] <= frames[-1][0] + 1.5] or path
    corners = [to_view(p[1], p[2]) for p in shown] + [to_view(p[1] + p[3], p[2] + p[4]) for p in shown]
    xs, ys = [c[0] for c in corners], [c[1] for c in corners]
    view_h, view_w = frames[0][1].shape[:2]
    w = min(max(max(xs) - min(xs) + 80, 200), 400, view_w)
    h = min(max(max(ys) - min(ys) + 60, 120), 200, view_h)
    x0 = min(max((min(xs) + max(xs)) // 2 - w // 2, 0), view_w - w)
    y0 = min(max((min(ys) + max(ys)) // 2 - h // 2, 0), view_h - h)
    images = []
    marker = CLIP_COLOURS - 1
    for t, v in frames:
        rgb = Image.fromarray(cv2.cvtColor(v[y0:y0 + h, x0:x0 + w], cv2.COLOR_BGR2RGB))
        # No dithering: its speckle compresses badly and the water is smooth.
        im = rgb.convert("P", palette=Image.ADAPTIVE, colors=marker, dither=Image.NONE)
        # The last palette slot is kept for the green box. Drawn before the
        # colour reduction, its thin line came out grey or black.
        im.putpalette(im.getpalette()[:3 * marker] + [0, 255, 0])
        p = min(path, key=lambda p: abs(p[0] - t))
        if abs(p[0] - t) <= 1.5:
            (x, y), (x1, y1) = to_view(p[1], p[2]), to_view(p[1] + p[3], p[2] + p[4])
            ImageDraw.Draw(im).rectangle([x - x0 - 6, y - y0 - 6, x1 - x0 + 6, y1 - y0 + 6], outline=marker)
        images.append(im)

    started = datetime.datetime.fromtimestamp(path[0][0])
    name = os.path.join(started.strftime("%Y-%m-%d"),
                        "%s_%d.gif" % (started.strftime("%H%M%S"), int(track["cx"])))
    full = os.path.join(CLIPS_DIR, name)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    # One frame per check, played at double speed.
    images[0].save(full, "GIF", save_all=True, append_images=images[1:],
                   duration=int(LIVE_CHECK_S * 500), loop=0)
    entry = {"file": name, "at": round(path[0][0]), "seconds": round(path[-1][0] - path[0][0])}
    with clips_lock:
        recent_clips = [entry] + recent_clips
    prune_clips(time.time())
    print("kite clip %s (%d frames, %d KB)" % (name, len(images), os.path.getsize(full) // 1024), flush=True)
    return name

# Kite boxes: a soft green (#4ade80), corner brackets rather than a full
# box, and a small label on a dark tag. 1 px corners, at the user's request
# (2 px looked heavy); on a phone, where the view is shrunk to about a
# third, the label shows where the kite is.
KITE_BGR = (128, 222, 74)
LABEL_SCALE = 0.42

def shade(view, x0, y0, x1, y1, alpha=0.6):
    """Darken a rectangle of the view (clipped to it), for a label to sit on."""
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, view.shape[1]), min(y1, view.shape[0])
    if x1 > x0 and y1 > y0:
        view[y0:y1, x0:x1] = (view[y0:y1, x0:x1] * (1 - alpha)).astype(np.uint8)

def draw_label(view, text, x, y, colour, scale=LABEL_SCALE):
    """Small text on a dark tag, readable on bright sky and water. (x, y) is
    the tag's bottom-left corner, nudged to stay inside the view."""
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    pad = 3
    x = min(max(x, 0), view.shape[1] - w - 2 * pad)
    y = min(max(y, h + base + 2 * pad), view.shape[0])
    shade(view, x, y - h - base - 2 * pad + 1, x + w + 2 * pad, y + 1)
    cv2.putText(view, text, (x + pad, y - base - pad + 2), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)

def draw_corners(view, x0, y0, x1, y1, colour, length=5):
    """The four corners of a box, 1 px thick."""
    for cx, cy, dx, dy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        cv2.line(view, (cx, cy), (cx + dx * length, cy), colour, 1)
        cv2.line(view, (cx, cy), (cx, cy + dy * length), colour, 1)

def percent(p):
    # Never "100%": it's the model's confidence, not a certainty.
    return "%d%%" % min(99, int(round(100 * p)))

def in_view(x, y):
    """Whether full-sensor (x, y) is in the public view. The search area
    reaches a little beyond it (above the chimneys on the right): kites there
    count, but get no public box or clip."""
    return CROP_W.start <= x < CROP_W.stop and CROP_H.start <= y < CROP_H.stop

def box_in_view(k):
    return in_view(k["x"] + k["w"] / 2.0, k["y"] + k["h"] / 2.0)

def to_view(x, y):
    """Levelled-frame (x, y) in public view pixels."""
    return int(round((x - CROP_W.start) * PUBLIC_SCALE)), int(round((y - CROP_H.start) * PUBLIC_SCALE))

def path_in_view(track):
    """At least half of a track's sightings are in the public view."""
    return 2 * sum(in_view(p[1] + p[3] / 2.0, p[2] + p[4] / 2.0) for p in track["path"]) >= len(track["path"])

# Detector results are in levelled-frame pixels; to_view maps them into the view.
# Each kite is labelled with the model's confidence, just "NN%" (the box
# says it's a kite; no label without a model), on the public view and
# /preview alike.
def draw_kites(view, kites):
    pad = 8
    for k in kites:
        if not box_in_view(k):
            continue
        (x, y), (x1, y1) = to_view(k["x"], k["y"]), to_view(k["x"] + k["w"], k["y"] + k["h"])
        draw_corners(view, x - pad, y - pad, x1 + pad, y1 + pad, KITE_BGR)
        # The tag above the box, or below it when the box is at the top edge.
        tag_y = y - pad - 3 if y - pad - 3 >= 18 else y1 + pad + 21
        if k.get("p") is not None:
            draw_label(view, percent(k["p"]), x - pad, tag_y, KITE_BGR)

def config_flag(name):
    """config.json's "learning" or "video" (see CONFIG_CHECK_S). An
    unreadable config keeps the last answers."""
    now = time.time()
    if now - config_flags["read"] >= CONFIG_CHECK_S:
        config_flags["read"] = now
        try:
            with open(CONFIG_PATH) as f:
                cfg = json.load(f)
            new = {"learning": bool(cfg.get("learning")), "video": bool(cfg.get("video", True))}
        except (OSError, ValueError, AttributeError):
            new = {}
        for key, on in new.items():
            if on != config_flags[key]:
                print({("learning", True): "learning mode on: nothing goes public",
                       ("learning", False): "learning mode off",
                       ("video", True): "all-day video on",
                       ("video", False): "all-day video off (config.json)"}[key, on], flush=True)
            config_flags[key] = on
    return config_flags[name]


def learning():
    """True in learning mode."""
    return config_flag("learning")

def public_boxes(state):
    """The kites to box on the public view: none while detection isn't
    running, so a stalled detector never leaves a stale box behind, and
    none in learning mode."""
    if not PUBLIC_KITE_BOXES or time.time() - state["checked"] >= 5 or learning():
        return []
    return [k for k in state["kites"] if box_in_view(k)]

def publish_boxed(state):
    """Publish the frame the detector just checked, with its kites boxed, so
    each box sits on its kite. Meanwhile the camera loop holds its newer
    frames back, so the view runs at the check rate (~1 s) and about half a
    second behind while kites are boxed. A kite missed this check keeps its
    box for one more, where it was last seen."""
    kites = public_boxes(state)
    if kites:
        frame = state["view"].copy()
        draw_kites(frame, kites)
        publish_frame(frame)

def draw_live(view, state):
    # Preview extras: the search area and the maybes, then the kites.
    ox, oy, s, pad = CROP_W.start, CROP_H.start, PUBLIC_SCALE, 10
    in_px = lambda pts: ((pts - [ox, oy]) * s).round().astype(np.int32)
    if state["area"] is not None:
        cv2.polylines(view, [in_px(state["area"])], True, (60, 60, 255), 1)
        # Zone boundaries as dashed lines across the area, names at the top.
        top, bottom = to_view(0, state["area"][:, 1].min())[1], to_view(0, state["area"][:, 1].max())[1]
        for z in state.get("zones", []):
            x = to_view(z["from_x"], 0)[0]
            if 0 < x < view.shape[1]:
                for y in range(top, bottom, 8):
                    cv2.line(view, (x, y), (x, min(y + 4, bottom)), (255, 200, 0), 1)
            label_x = max(x, 0) + 4
            if label_x < view.shape[1] - 40:
                cv2.putText(view, z["name"], (label_x, top - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1)
        # Named areas (west beach, the kiddie pool) may overlap the zones. The
        # kiddie pool is the rest of the water: just its name, no outline.
        for a in state.get("areas", []):
            pts = in_px(a["polygon"])
            if "label" in a:
                lx, ly = to_view(a["label"][0], a["label"][1])
                at = (lx + 4, ly + 5)
            else:
                cv2.polylines(view, [pts], True, (233, 133, 144), 1, cv2.LINE_AA)
                at = (int(pts[:, 0].min()) + 4, int(pts[:, 1].max()) + 14)
            cv2.putText(view, a["name"], at, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (233, 133, 144), 1, cv2.LINE_AA)
    # Maybes (yellow) with the model's confidence under the box; they stay
    # off the public view.
    for k in state["maybe"]:
        if not box_in_view(k):
            continue
        (x, y), (x1, y1) = to_view(k["x"], k["y"]), to_view(k["x"] + k["w"], k["y"] + k["h"])
        cv2.rectangle(view, (x - pad, y - pad), (x1 + pad, y1 + pad), (0, 215, 255), 1)
        if k.get("p") is not None:
            draw_label(view, percent(k["p"]), x - pad, y1 + pad + 18, (0, 215, 255))
    draw_kites(view, state["kites"])

def level(raw):
    """The camera frame turned level (ROTATE_DEG), same size."""
    if LEVEL is None:
        return raw
    return cv2.warpAffine(raw, LEVEL, (raw.shape[1], raw.shape[0]), flags=cv2.INTER_LINEAR)

def crop(frame):
    # A new image, so the text drawn on the public view never touches the raw frame.
    view = frame[CROP_H, CROP_W].copy()
    for x0, y0, x1, y1 in PRIVATE:
        x0, x1 = max(x0, CROP_W.start) - CROP_W.start, min(x1, CROP_W.stop) - CROP_W.start
        y0, y1 = max(y0, CROP_H.start) - CROP_H.start, min(y1, CROP_H.stop) - CROP_H.start
        if x1 > x0 and y1 > y0:
            # Heavy enough that nobody is recognisable, even standing up
            # (45 px at the public view's scale).
            k = int(round(45 / PUBLIC_SCALE))
            view[y0:y1, x0:x1] = cv2.blur(view[y0:y1, x0:x1], (k, k))
    if view.shape[:2] != (PUBLIC_H, PUBLIC_W):
        view = cv2.resize(view, (PUBLIC_W, PUBLIC_H), interpolation=cv2.INTER_AREA)
    return view

def save_sample(raw):
    """Save a sample. For a band sample, also its search spots (if the search
    model is on), and return (day, name without .jpg, band box, first burst image) for its burst;
    None for a full frame or if it wasn't saved."""
    global last_full_sample
    stamp = time.time()
    full = stamp - last_full_sample >= SAMPLE_FULL_EVERY_S
    spots = latest_spots
    if not full and spots is not None and 0 <= stamp - spots[0] <= SPOTS_MAX_AGE_S:
        stamp, spots, raw = spots
    else:
        spots = None
    now = datetime.datetime.fromtimestamp(stamp)
    day_dir = os.path.join(SAMPLES_DIR, now.strftime("%Y-%m-%d"))
    try:
        os.makedirs(day_dir, exist_ok=True)
    except OSError as e:
        print("sample not saved: %s" % e, flush=True)
        return None
    name, image, box = now.strftime("%H%M%S.jpg"), raw, None
    if not full:
        try:
            with open(WATER_PATH) as f:
                x0, y0, x1, y1 = finder.band(json.load(f)["polygon"])
            name = now.strftime("%H%M%S") + "_band_%d_%d.jpg" % (x0, y0)
            image, box = raw[y0:y1, x0:x1], (x0, y0, x1, y1)
        except (OSError, ValueError, KeyError):
            pass  # no water area: keep the full frame
    if image is raw:
        last_full_sample = time.time()
    if box is not None and spots is not None:
        # Write first: the labeller takes a sample once its .jpg is there.
        try:
            with open(os.path.join(day_dir, name[:-4] + ".spots.json"), "w") as f:
                json.dump([[cx, cy, round(score, 3)] for cx, cy, score in spots], f)
        except OSError as e:
            print("search spots not saved: %s" % e, flush=True)
    cv2.imwrite(os.path.join(day_dir, name), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return None if box is None else (now.strftime("%Y-%m-%d"), name[:-4], box, image.copy())

def save_burst(path, frames):
    """The seconds after a sample, stacked top to bottom into one JPEG (written
    under a temporary name, then renamed, so the labeller never reads half a
    file). A new day's folder also deletes the days past BURST_KEEP_DAYS."""
    try:
        day_dir = os.path.dirname(path)
        if not os.path.isdir(day_dir):
            os.makedirs(day_dir, exist_ok=True)
            oldest = (datetime.date.today() - datetime.timedelta(days=BURST_KEEP_DAYS - 1)).strftime("%Y-%m-%d")
            for d in os.listdir(BURSTS_DIR):
                if re.match(r"^\d{4}-\d{2}-\d{2}$", d) and d < oldest:
                    shutil.rmtree(os.path.join(BURSTS_DIR, d), ignore_errors=True)
        cv2.imwrite(path[:-4] + ".part.jpg", np.vstack(frames), [cv2.IMWRITE_JPEG_QUALITY, 85])
        os.replace(path[:-4] + ".part.jpg", path)
    except Exception:
        traceback.print_exc()

class Recorder:
    """The all-day video (VIDEO_DIR). Used by the camera thread only. If
    anything fails, recording stops for VIDEO_RETRY_S; the camera never does."""

    def __init__(self):
        self.writer = None
        self.times = None
        self.hour = None
        self.box = None
        self.failed = 0.0

    def write(self, raw, now):
        hour = time.strftime("%Y-%m-%d %H", time.localtime(now))
        if self.writer is not None and hour != self.hour:
            self.stop()  # a new file each hour
        if self.writer is None:
            if now - self.failed < VIDEO_RETRY_S:
                return
            self.start(raw, now, hour)
            if self.writer is None:
                return
        x0, y0, x1, y1 = self.box
        try:
            self.writer.write(np.ascontiguousarray(raw[y0:y1, x0:x1]))
            self.times.write("%.2f\n" % now)
        except Exception:
            traceback.print_exc()
            self.stop()
            self.failed = now

    def start(self, raw, now, hour):
        try:
            with open(WATER_PATH) as f:
                x0, y0, x1, y1 = finder.band(json.load(f)["polygon"])
            # The encoder wants even sizes, and whole 16 px blocks suit it best.
            fh, fw = raw.shape[:2]
            x1 = x0 + (min(fw, x0 + -(-(x1 - x0) // 16) * 16) - x0) // 2 * 2
            y1 = y0 + (min(fh, y0 + -(-(y1 - y0) // 16) * 16) - y0) // 2 * 2
            prune_video()
            local = time.localtime(now)
            day_dir = os.path.join(VIDEO_DIR, time.strftime("%Y-%m-%d", local))
            os.makedirs(day_dir, exist_ok=True)
            base = os.path.join(day_dir, time.strftime("%H%M%S", local) + "_band_%d_%d" % (x0, y0))
            writer = cv2.VideoWriter(VIDEO_PIPELINE % (VIDEO_QP, VIDEO_QP, base + ".h265"),
                                     cv2.CAP_GSTREAMER, 0, 2.0, (x1 - x0, y1 - y0), True)
            if not writer.isOpened():
                raise RuntimeError("the video writer didn't open")
            times = open(base + ".txt", "a", buffering=1)  # a line per frame
        except Exception:
            traceback.print_exc()
            self.failed = now
            return
        self.writer, self.times, self.box, self.hour = writer, times, (x0, y0, x1, y1), hour
        print("recording %s.h265" % base, flush=True)

    def stop(self):
        if self.writer is not None:
            try:
                self.writer.release()  # end of stream: the encoder writes out its last frames
            except Exception:
                traceback.print_exc()
            self.writer = None
        if self.times is not None:
            self.times.close()
            self.times = None

recorder = Recorder()

def prune_video():
    """Delete the oldest days of video (never today's) while there's more than
    VIDEO_KEEP_GB of it or less than VIDEO_MIN_FREE_GB free on the card."""
    os.makedirs(VIDEO_DIR, exist_ok=True)
    today = time.strftime("%Y-%m-%d")
    days = sorted(d for d in os.listdir(VIDEO_DIR) if re.match(r"^\d{4}-\d{2}-\d{2}$", d) and d < today)
    total = sum(e.stat().st_size for d in os.listdir(VIDEO_DIR) if os.path.isdir(os.path.join(VIDEO_DIR, d))
                for e in os.scandir(os.path.join(VIDEO_DIR, d)) if e.is_file())
    for d in days:
        st = os.statvfs(VIDEO_DIR)
        if total <= VIDEO_KEEP_GB * 1e9 and st.f_bavail * st.f_frsize >= VIDEO_MIN_FREE_GB * 1e9:
            break
        path = os.path.join(VIDEO_DIR, d)
        total -= sum(e.stat().st_size for e in os.scandir(path) if e.is_file())
        shutil.rmtree(path, ignore_errors=True)
        print("video: deleted %s" % d, flush=True)

def watermark(frame):
    fnt=cv2.FONT_HERSHEY_DUPLEX
    frame=cv2.putText(frame, datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), (30,50),fnt,1.5,(112,0,255),2)
    frame=cv2.putText(frame, "powered by friendlyantz", (30, 100),fnt,1.0,(112,0,55),1)

    # PayID bar in the bottom-right corner, over the buildings: on the left
    # the water reaches the bottom of the view.
    text = "buy CEO a beer --> PayID: friendlyantz@up.me"
    (text_w, _), _ = cv2.getTextSize(text, fnt, 1.0, 2)
    h, w = frame.shape[:2]
    x = w - 20 - text_w
    frame=cv2.rectangle(frame,(x - 10, h - 10),(w - 10, h - 50),(175,175,175),-1)
    frame=cv2.putText(frame, text, (x, h - 20),fnt,1.0,(255,127,0),2)

def blur(frame):
    # BLUR
    height, width = frame.shape[:2]
    start_x = int(0.55 * width)
    end_x = width
    start_y = int(0.65 * height)
    end_y = height
    region_to_blur = frame[start_y:end_y, start_x:end_x]
    blurred_region = cv2.GaussianBlur(region_to_blur, (25, 25), 0)

    frame[start_y:end_y, start_x:end_x] = blurred_region

    # BLUR
    height, width = frame.shape[:2]
    start_x = int(0.75 * width)  
    end_x = width
    start_y = int(0.00 * height)
    end_y = height
    region_to_blur = frame[start_y:end_y, start_x:end_x]
    blurred_region = cv2.GaussianBlur(region_to_blur, (25, 25), 0)
    frame[start_y:end_y, start_x:end_x] = blurred_region

def publish_frame(frame):
    global latest_jpeg, frame_id
    # Quality 85 looks the same as the default 95 at about half the bytes.
    ok, encoded_image = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return
    with frame_ready:
        latest_jpeg = encoded_image.tobytes()
        frame_id += 1
        frame_ready.notify_all()

def encodeFrame():
    last_sent = 0
    while True:
        # Block until the camera has produced a frame this viewer hasn't had.
        with frame_ready:
            frame_ready.wait_for(lambda: frame_id != last_sent, timeout=10)
            if frame_id == last_sent:
                continue
            last_sent = frame_id
            jpeg = latest_jpeg

        yield(b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' +
            jpeg + b'\r\n')

def from_lan():
    # Visitors from the internet arrive through the Cloudflare tunnel, and
    # Cloudflare adds CF-Connecting-IP to every such request (visitors can't
    # remove it). Requests on the home network come straight from a private
    # address without it.
    if "CF-Connecting-IP" in request.headers:
        return False
    try:
        return ipaddress.ip_address(request.remote_addr).is_private
    except ValueError:
        return False

# The live page as an app (Add to Home Screen): its manifest, service worker
# and icons, from static/ but served at the root, where the service worker
# has to be to look after the whole site. The manifest and service worker are
# checked on every visit, so a change reaches installed apps at once; the
# icons may be kept for a day.
APP_FILES = {
    "manifest.webmanifest": ("application/manifest+json", "no-cache"),
    "sw.js": ("text/javascript", "no-cache"),
    "favicon.ico": ("image/x-icon", "public, max-age=86400"),
    "favicon.svg": ("image/svg+xml", "public, max-age=86400"),
    "apple-touch-icon.png": ("image/png", "public, max-age=86400"),
    "icons/icon-192.png": ("image/png", "public, max-age=86400"),
    "icons/icon-512.png": ("image/png", "public, max-age=86400"),
    "icons/icon-maskable-192.png": ("image/png", "public, max-age=86400"),
    "icons/icon-maskable-512.png": ("image/png", "public, max-age=86400"),
}

# Visitors from the internet (through the Cloudflare tunnel) can reach only
# the public page and what it loads. Everything else is home-network only
# and answers "not found" from outside, including any route added later
# unless it's listed here. LAN-only pages send outsiders to the live page.
PUBLIC_PATHS = {"/", "/live", "/latest.jpg", "/kites/recent.js"} | {"/" + name for name in APP_FILES}
PUBLIC_CLIP = re.compile(r"^/kites/\d{4}-\d{2}-\d{2}/\d{6}_\d+\.gif$")
SEND_TO_LIVE = {"/stream", "/preview"}

@app.before_request
def public_allowlist():
    if from_lan() or request.path in PUBLIC_PATHS or PUBLIC_CLIP.match(request.path):
        return None
    if request.path in SEND_TO_LIVE:
        return send_to_live()
    abort(404)

def send_to_live():
    response = redirect("/live")
    # Keep the Location relative. Werkzeug 2.0 makes it absolute from the
    # request, which says http:// behind the tunnel and costs visitors an
    # extra redirect to https.
    response.autocorrect_location_header = False
    return response

# LAN only. Every viewer gets their own copy of every frame (1-2 Mbit/s),
# which Cloudflare can't cache, so outside viewers would use up the home
# upload. Visitors from outside go to the cached /live page instead.
@app.route("/stream")
def streamFrames():
    if not from_lan():
        return send_to_live()
    return Response(encodeFrame(), mimetype = "multipart/x-mixed-replace; boundary=frame")

# Latest frame as a cacheable JPEG. Cloudflare keeps a copy for
# SNAPSHOT_MAX_AGE_S, so the home connection serves it about once per
# interval no matter how many people are watching.
@app.route("/latest.jpg")
def latest_snapshot():
    # A cached page can be up to PAGE_MAX_AGE_S old, so allow that many slots back.
    off = off_slot(SNAPSHOT_MAX_AGE_S, PAGE_MAX_AGE_S // SNAPSHOT_MAX_AGE_S + 2)
    if off:
        return off
    with frame_ready:
        jpeg = latest_jpeg
    if jpeg is None:
        return Response("camera starting", status=503,
            headers={"Retry-After": str(SNAPSHOT_MAX_AGE_S), "Cache-Control": "no-store"})
    return Response(jpeg, mimetype="image/jpeg",
        headers={"Cache-Control": "public, max-age=%d" % SNAPSHOT_MAX_AGE_S})

def off_slot(interval_s, window):
    """A redirect to the current shared URL if the request isn't for one.

    Cloudflare keys its cache on the full URL, so a made-up ?t= (or any
    other parameter) would skip the cache and pull a fresh copy from home
    each time. Only ?t= within window slots of now is served; anything
    else is sent to the current slot, which is cached."""
    now = int(time.time() // interval_s)
    t = request.args.get("t")
    if set(request.args) <= {"t"}:
        if t is None:
            return None
        try:
            if abs(int(t) - now) <= window:
                return None
        except ValueError:
            pass
    response = redirect("%s?t=%d" % (request.path, now))
    response.autocorrect_location_header = False
    response.headers["Cache-Control"] = "no-store"
    return response

# The homepage is the live page: Cloudflare serves its images from cache,
# while the old homepage (a 200 KB still) came from the home connection on
# every visit.
def page_conditions():
    """Public weather links and the tide source link from the Jetson config."""
    try:
        with open(CONFIG_PATH) as f:
            config = json.load(f)
    except (OSError, ValueError):
        return [], None
    links = [l for l in config.get("links", [])
             if str(l.get("url", "")).startswith(("https://", "http://")) and l.get("label")]
    tides = config.get("tides")
    tide_url = tides.get("bom_url") if isinstance(tides, dict) else None
    return links, tide_url if str(tide_url).startswith("https://www.bom.gov.au/") else None

@app.route("/")
@app.route("/live")
def live():
    # Same interval number the page's script uses, so even the first image
    # is a shared URL. A bare /latest.jpg would sit in browser caches for
    # hours, because Cloudflare raises the browser max-age to 4 h.
    bucket = int(time.time() // SNAPSHOT_MAX_AGE_S)
    links, tide_url = page_conditions()
    response = Response(render_template("live.html", interval_s=SNAPSHOT_MAX_AGE_S, bucket=bucket,
                                        recent_s=RECENT_EVERY_S, links=links, tide_url=tide_url))
    response.headers["Cache-Control"] = "public, max-age=%d" % PAGE_MAX_AGE_S
    return response

def app_file(name):
    mimetype, cache_control = APP_FILES[name]
    response = send_from_directory(app.static_folder, name, mimetype=mimetype)
    response.headers["Cache-Control"] = cache_control
    return response

for file_name in APP_FILES:
    app.add_url_rule("/" + file_name, "app_file_" + re.sub(r"\W", "_", file_name), app_file,
                     defaults={"name": file_name})

# LAN only while kite detection is being tuned: the public view with boxes
# around detected kites, about once a second.
@app.route("/preview")
def preview():
    if not from_lan():
        return send_to_live()
    return render_template("preview.html", check_s=LIVE_CHECK_S)

@app.route("/preview.jpg")
def preview_image():
    if not from_lan():
        abort(403)
    state = live_state
    # The frame the detector checked, so the boxes line up; else the newest.
    view = state.get("view") if time.time() - state["checked"] < 5 else None
    if view is None:
        view = latest_view
    if view is None:
        abort(503)
    view = view.copy()
    draw_live(view, state)
    ok, jpeg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return Response(jpeg.tobytes(), mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

# LAN only: the whole sensor picture, for aiming and focusing the camera
# (after a lens change). /full refreshes it about once a second with a
# centre cross; /full.jpg?w=N scales it to N px wide (default full size).
FULL_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Full frame</title>
<style>body{margin:0;background:#000;color:#ccc;font:14px sans-serif}#w{position:relative}
img{width:100%;display:block}.h,.v{position:absolute;background:rgba(255,60,60,.7)}
.h{left:0;right:0;top:50%;height:1px}.v{top:0;bottom:0;left:50%;width:1px}p{margin:6px 8px}
a{color:#9cf}</style></head><body><div id="w"><img id="f" alt="full frame"><div class="h"></div>
<div class="v"></div></div><p><span id="s">loading</span> &middot; <a id="z" href="#">full size</a></p>
<script>
var img = document.getElementById("f"), s = document.getElementById("s"), w = 1632;
document.getElementById("z").onclick = function (e) {
  e.preventDefault(); w = w ? 0 : 1632; this.textContent = w ? "full size" : "half size"; };
function next() {
  var n = new Image();
  n.onload = function () { img.src = n.src; s.textContent = new Date().toLocaleTimeString(); setTimeout(next, 1000); };
  n.onerror = function () { s.textContent = "no picture (camera asleep?)"; setTimeout(next, 3000); };
  n.src = "/full.jpg?w=" + w + "&t=" + Date.now();
}
next();
</script></body></html>"""

@app.route("/full")
def full_page():
    if not from_lan():
        abort(403)
    return Response(FULL_PAGE, mimetype="text/html", headers={"Cache-Control": "no-store"})

@app.route("/full.jpg")
def full_image():
    if not from_lan():
        abort(403)
    frames = latest_frames
    if frames is None:
        abort(503)
    raw = frames[0]
    w = request.args.get("w", type=int)
    if w and 0 < w < raw.shape[1]:
        raw = cv2.resize(raw, (w, raw.shape[0] * w // raw.shape[1]), interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return Response(jpeg.tobytes(), mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

@app.route("/preview.json")
def preview_status():
    if not from_lan():
        abort(403)
    state = live_state
    response = jsonify(ready=state["ready"], kites=state["kites"], maybe=state["maybe"], wind=latest_wind(),
        dark=bool(state.get("dark")),
        checked_s_ago=round(time.time() - state["checked"], 1) if state["checked"] else None)
    response.headers["Cache-Control"] = "no-store"
    return response

def midnight(when):
    """Unix time of the local midnight that starts when's day."""
    lt = time.localtime(when)
    return time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 0, 0, 0, 0, 0, -1))

def clock_s(when):
    """when as seconds after midnight on the local clock (so a day with a
    daylight-saving change still lines up with the others)."""
    lt = time.localtime(when)
    return lt.tm_hour * 3600 + lt.tm_min * 60 + lt.tm_sec

def camera_day(when):
    """(first light, dusk) on when's local day, when the camera is up;
    06:00-21:00 without a location. Worked out once a day."""
    day = time.strftime("%Y-%m-%d", time.localtime(when))
    if day not in camera_days:
        span = sun.light_span(CONFIG_PATH, sun.CAMERA_ELEVATION, when)
        if span is None:
            span = (midnight(when) + 6 * 3600, midnight(when) + 21 * 3600)
        if len(camera_days) > 3:
            camera_days.clear()
        camera_days[day] = span
    return camera_days[day]

def tide_bins(points, times, start, count):
    """Predicted metres at the strip's bin boundaries, including the last edge."""
    samples = []
    for t in range(start, start + (count + 1) * STRIP_BIN_S, STRIP_BIN_S):
        i = bisect.bisect_right(times, t)
        if i and times[i - 1] == t:
            samples.append(points[i - 1][1])
        elif 0 < i < len(times) and times[i] - times[i - 1] <= 12 * 3600:
            # Ease between BOM's published high and low water predictions.
            left, right = points[i - 1], points[i]
            progress = (t - left[0]) / (right[0] - left[0])
            weight = (1 - math.cos(math.pi * progress)) / 2
            samples.append(round(left[1] + weight * (right[1] - left[1]), 3))
        else:
            samples.append(None)
    return samples if any(sample is not None for sample in samples) else None


def tide_points():
    """Load verified, time-ordered [Unix timestamp, metres] prediction pairs."""
    try:
        with open(TIDE_POINTS) as f:
            points = [(int(t), float(h)) for t, h in json.load(f)]
        if any(not math.isfinite(h) for _, h in points):
            return []
        if any(left[0] >= right[0] for left, right in zip(points, points[1:])):
            return []
        return points
    except (OSError, ValueError, TypeError, OverflowError):
        return []


def kite_days(now):
    """Kiting yesterday and today (so far), for the strip on the public page.

    Counted like the ntfy messages and Bora (notify.py's bar), so all three
    agree. Only sessions of notify.MIN_TRACKS+ tracks count: a single track
    the model lets through would otherwise sit on the page all day.
      start, end: the clock axis both days share, in seconds after midnight,
        on STRIP_BIN_S marks: the earlier first light to the later dusk,
        widened to any kiting outside them
      zones: the zone names, left to right as in the picture
      days: yesterday then today, each {"from": Unix time of its first bin,
        "peaks": the most kites out at once in each bin, up to now,
        "where": per bin, the seconds of kite-time in each zone (null if none)}
    A zone goes by where the kite is, and a kite flies downwind of its
    rider, so "where" is a rough guide to where people ride."""
    today = midnight(now)
    days = [midnight(today - 12 * 3600), today]
    try:
        tracks = [t for t in notify.kite_tracks(TRACKS_DB, days[0]) if t[0] <= now]
    except sqlite3.Error:
        tracks = []  # no tracks.db yet
    tracks = [t for s in notify.sessions(tracks) if len(s) >= notify.MIN_TRACKS for t in s]
    try:
        with open(WATER_PATH) as f:
            water = json.load(f)
        zones = sorted(water.get("zones", []), key=lambda z: z["from_x"])
        valid_from = time.mktime(time.strptime(water["valid_from"], "%Y-%m-%d %H:%M:%S"))
    except (OSError, ValueError, KeyError):
        zones, valid_from = [], now
    names = [z["name"] for z in zones]
    spans = [camera_day(d + 12 * 3600) for d in days]
    start = min([clock_s(s[0]) for s in spans] + [clock_s(t[0]) for t in tracks])
    end = max([clock_s(s[1] - 1) + 1 for s in spans] + [clock_s(t[1]) for t in tracks])
    start, end = start // STRIP_BIN_S * STRIP_BIN_S, -(-end // STRIP_BIN_S) * STRIP_BIN_S
    count = (end - start) // STRIP_BIN_S
    tides = tide_points()
    tide_times = [t for t, _ in tides]
    out = []
    for d in days:
        lt = time.localtime(d)
        first = int(time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday,
                                 start // 3600, start % 3600 // 60, 0, 0, 0, -1)))
        peaks = []
        for b in range(first, first + end - start, STRIP_BIN_S):
            if b > now:
                break
            inside = [(max(t[0], b), min(t[1], b + STRIP_BIN_S)) for t in tracks if t[0] < b + STRIP_BIN_S and t[1] > b]
            peaks.append(notify.peak(inside))
        where = [None] * len(peaks)
        for t in tracks:
            if t[0] < valid_from:
                continue  # logged before the camera moved: the zones were elsewhere
            path = t[3]
            for i, p in enumerate(path):
                k = int((p[0] - first) // STRIP_BIN_S)
                zone = finder.zone_of(p[1] + p[3] / 2.0, zones)
                if not 0 <= k < len(peaks) or zone is None:
                    continue
                if where[k] is None:
                    where[k] = [0.0] * len(names)
                # Each sighting stands for the time until the next (capped), as on the Tracks page.
                where[k][names.index(zone)] += min(path[i + 1][0] - p[0], 2.0) if i + 1 < len(path) else 1.0
        out.append({"from": first, "peaks": peaks,
                    "where": [w and [int(round(s)) for s in w] for w in where],
                    "wind": wind_bins(first, len(peaks)),
                    "forecast": forecast_bins(first, count, now) if d == today else None,
                    "tide": tide_bins(tides, tide_times, first, count) if tides else None})
    return {"start": start, "end": end, "bin": STRIP_BIN_S, "zones": names, "days": out}


COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
# The forecast is a model's wind over a ~10 km cell; the station on the
# shore often reads stronger (15 Dec 2026: 9-10 kt against the model's 6-7).
# So it's scaled by how the last FORECAST_MATCH_S of readings compared with
# the model for those times (within FORECAST_SCALE), to carry on from them.
FORECAST_MATCH_S = 3 * 3600
FORECAST_SCALE = (0.6, 2.0)


def forecast_bins(first, n, now):
    """Today's forecast for n strip bins from first: [speed kt, gust kt,
    direction] for the bin holding now and every later one, None before."""
    out = [None] * n
    try:
        conn = sqlite3.connect("file:%s?mode=ro" % WIND_DB, uri=True, timeout=5)
        hours = conn.execute("SELECT hour, speed_kt, gust_kt, dir_deg FROM forecast WHERE hour >= ? ORDER BY hour",
                             (time.strftime("%Y-%m-%d %H:00:00", time.localtime(first - 3600 - FORECAST_MATCH_S)),)).fetchall()
        obs = conn.execute("SELECT observed, speed_kt FROM wind WHERE observed >= ? AND speed_kt IS NOT NULL",
                           (time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now - FORECAST_MATCH_S)),)).fetchall()
        conn.close()
    except sqlite3.Error:
        return out
    pts = [(time.mktime(time.strptime(h, "%Y-%m-%d %H:%M:%S")), s, g if g is not None else s, d)
           for h, s, g, d in hours if s is not None]
    if len(pts) < 2:
        return out
    times = [p[0] for p in pts]

    def at(t):
        i = bisect.bisect(times, t)
        if i == 0 or i == len(pts):
            return None
        (t0, s0, g0, d0), (t1, s1, g1, d1) = pts[i - 1], pts[i]
        f = (t - t0) / (t1 - t0)
        return s0 + (s1 - s0) * f, g0 + (g1 - g0) * f, d0 if f < 0.5 else d1

    pairs = [(s, at(time.mktime(time.strptime(o, "%Y-%m-%d %H:%M:%S")))) for o, s in obs]
    pairs = [(s, f[0]) for s, f in pairs if f and f[0] > 0]
    scale = 1.0
    if len(pairs) >= 6:
        scale = min(max(sum(s for s, _ in pairs) / sum(f for _, f in pairs), FORECAST_SCALE[0]), FORECAST_SCALE[1])
    for k in range(max(0, int((now - first) // STRIP_BIN_S)), n):
        f = at(first + (k + 0.5) * STRIP_BIN_S)
        if f:
            out[k] = [round(f[0] * scale), round(f[1] * scale),
                      "" if f[2] is None else COMPASS[int((f[2] % 360) / 22.5 + 0.5) % 16]]
    return out


def wind_bins(first, n):
    """The station's wind for n strip bins from first: per bin [speed kt,
    gust kt, direction] of its latest reading, or None. BOM reports every
    10 minutes, about one reading a bin."""
    out = [None] * n
    try:
        conn = sqlite3.connect("file:%s?mode=ro" % WIND_DB, uri=True, timeout=5)
        rows = conn.execute("SELECT observed, speed_kt, gust_kt, dir FROM wind WHERE observed >= ? AND observed < ?"
                            " ORDER BY observed",
                            (time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(first)),
                             time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(first + n * STRIP_BIN_S)))).fetchall()
        conn.close()
    except sqlite3.Error:
        return out
    for observed, speed, gust, direction in rows:
        if speed is None:
            continue
        k = int((time.mktime(time.strptime(observed, "%Y-%m-%d %H:%M:%S")) - first) // STRIP_BIN_S)
        if 0 <= k < n:
            out[k] = [round(speed), None if gust is None else round(gust), direction or ""]
    return out

# The newest kite clips and today's strip for the public page. Served as .js
# because Cloudflare caches by file extension and leaves .json alone; the
# page asks for the current 30 s slot (?t=), like the image, so every viewer
# shares one copy.
@app.route("/kites/recent.js")
def recent_kites():
    off = off_slot(RECENT_EVERY_S, 2)
    if off:
        return off
    now = time.time()
    slot = int(now // RECENT_EVERY_S)
    if strip_cache["slot"] != slot:
        strip_cache["value"], strip_cache["slot"] = kite_days(now), slot
    clips = [c for c in recent_clips if c["at"] >= now - CLIP_KEEP_S][:RECENT_SHOWN]
    body = json.dumps({"clips": [{"url": "/kites/" + c["file"], "at": c["at"], "seconds": c["seconds"]}
                                 for c in clips],
                       "days": strip_cache["value"]})
    return Response(body, mimetype="application/json",
                    headers={"Cache-Control": "public, max-age=%d" % RECENT_EVERY_S})

@app.route("/kites/<day>/<name>.gif")
def kite_clip(day, name):
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", day) or not re.match(r"^\d{6}_\d+$", name):
        abort(404)
    response = send_from_directory(os.path.join(CLIPS_DIR, day), name + ".gif")
    # A clip never changes once written, and is deleted after CLIP_KEEP_S, so
    # caches may keep it that long and no longer.
    response.headers["Cache-Control"] = "public, max-age=%d, immutable" % CLIP_KEEP_S
    return response

def latest_wind():
    """Newest station reading, re-read at most once a minute; None if none."""
    if time.time() - wind_cache["read"] >= 60:
        wind_cache["read"] = time.time()
        try:
            conn = sqlite3.connect("file:%s?mode=ro" % WIND_DB, uri=True, timeout=5)
            row = conn.execute("SELECT observed, speed_kt, gust_kt, dir_deg, dir FROM wind"
                               " ORDER BY observed DESC LIMIT 1").fetchone()
            conn.close()
            wind_cache["value"] = dict(zip(("observed", "speed_kt", "gust_kt", "dir_deg", "dir"), row)) if row else None
        except sqlite3.Error:
            wind_cache["value"] = None
    return wind_cache["value"]

# LAN only: the latest logged kite tracks, summarised, for working on the
# spot-conditions rules.
@app.route("/tracks.json")
def recent_tracks():
    if not from_lan():
        abort(403)
    try:
        with open(WATER_PATH) as f:
            zones = json.load(f).get("zones", [])
        conn = sqlite3.connect(TRACKS_DB, timeout=10)
        rows = conn.execute("SELECT id, started, ended, hits, clip, path, kite_p FROM tracks"
                            " ORDER BY started DESC LIMIT 50").fetchall()
        conn.close()
    except (OSError, ValueError, sqlite3.Error):
        rows, zones = [], []
    out = []
    for tid, started, ended, hits, clip, path, kite_p in rows:
        pts = json.loads(path)
        xs = [p[1] + p[3] / 2.0 for p in pts]
        names = [finder.zone_of(x, zones) for x in xs]
        secs = max(ended - started, 1)
        out.append({"id": tid, "start": datetime.datetime.fromtimestamp(started).strftime("%Y-%m-%d %H:%M:%S"),
                    "seconds": round(ended - started), "hits": hits, "clip": clip, "kite_p": kite_p,
                    "x_from": round(min(xs)), "x_to": round(max(xs)),
                    "zones": {n: round(names.count(n) / float(len(names)), 2) for n in set(names) if n},
                    "sideways_px_per_s": round(sum(abs(b - a) for a, b in zip(xs, xs[1:])) / secs, 1)})
    response = jsonify(tracks=out)
    response.headers["Cache-Control"] = "no-store"
    return response

# check to see if this is the main thread of execution
if __name__ == '__main__':

    # Create a thread and attach the method that captures the image frames, to it
    process_thread = threading.Thread(target=captureFrames)
    process_thread.daemon = True

    # Start the thread
    process_thread.start()

    # Kite detection reads the newest frame on its own schedule, so a slow
    # check never holds up the camera or the public view.
    threading.Thread(target=detectKites, daemon=True).start()

    # systemctl stop sends SIGTERM. Let the capture thread release the
    # camera first: if the process dies holding it,
    # nvargus-daemon can get stuck and the next start fails with
    # "Failed to create CameraProvider".
    def shutdown(signum, _frame):
        stop_requested.set()
        process_thread.join(timeout=5)
        sys.exit(0)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    # start the Flask Web Application
    # While it can be run on any feasible IP, IP = 0.0.0.0 renders the web app on
    # the host machine's localhost and is discoverable by other machines on the same network 
    app.run(
            "0.0.0.0", 
            port="5000",
            # debug=True
            )
