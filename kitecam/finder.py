"""Find kite candidates: small coloured or dark dots on the water that weren't
there a minute earlier.

On the fisheye lens a kite is only a few pixels wide, so this doesn't try to
recognise kites. It finds everything that might be one; the labelling page and
later a small trained model decide which ones are.
"""
import collections
import datetime
import json
import os
import re

import cv2
import numpy as np

FRAME_W, FRAME_H = 3264, 2464

# How big things look: pixels for each pixel of the first view (a wide lens,
# to 13 Dec 2026), which the sizes, distances and speeds below were tuned
# on. The narrower lens fitted on 13 Dec 2026 shows the bay 2.34x as big
# (measured from landmarks), so they're scaled by px(), crops too (CUT).
# Sensor noise doesn't grow with the lens, so the smallest sizes scale too.
VIEW_SCALE = 2.34


def px(n):
    """n pixels of the first view, in this view's pixels."""
    return int(round(n * VIEW_SCALE))


def px_area(n):
    return int(round(n * VIEW_SCALE ** 2))


def px_odd(n):
    """An odd kernel size, for filters that need one."""
    return px(n) | 1

# Window for the local water colour. Kites are much smaller, so the median
# shows the water around them, not the kite.
MEDIAN_K = px_odd(21)
# How far a pixel must stand out from the water around it. Colour counts in
# any direction; brightness only when darker, because whitecaps, glints and
# white sails are brighter than the water and kites are colourful or dark.
COLOUR_T = 12
DARK_T = 22
# A kite is at least 2x2 pixels; hairlines are masts and palm-frond edges.
MIN_AREA, MIN_SIDE, MAX_AREA, MAX_SIDE = px_area(4), px(2), px_area(600), px(50)
MAX_PER_FRAME = 30
# The model looks at CROP x CROP pixels. The square cut around a candidate
# (saved, shown for labelling) is CUT wide: CROP pixels of the first view,
# about the kite and some water around it. prep() shrinks it to CROP, so
# the model sees things at the size it learnt them, and crops saved
# before 13 Dec 2026 (CROP wide) still train alongside. A CUT of only
# CROP pixels on the narrower lens was filled by a flag.
CROP = 64
CUT = px(CROP)
# Spots that keep turning up in the same place (swaying palms, the pier,
# marina masts) are marked busy. Kites move on, so they rarely trip this.
BUSY_CELL = px(24)
BUSY_DECAY = 0.95
BUSY_LEVEL = 3.0


# Saved samples keep only a band around the water area, with room for the
# labelling page's wider view: about a tenth of the full frame. The file is
# HHMMSS_band_X_Y.jpg, X and Y being the band's top-left corner in
# full-sensor pixels. Plain HHMMSS.jpg is a full frame.
BAND_MARGIN_X, BAND_MARGIN_Y = 160, 120
BAND_NAME = re.compile(r"_band_(\d+)_(\d+)\.jpg$")


def band(polygon):
    """(x0, y0, x1, y1) of the band to save for a water area polygon."""
    x, y, w, h = cv2.boundingRect(np.array(polygon, np.int32))
    # Start on JPEG's 16-pixel block grid, like the full frame.
    x0, y0 = max(0, x - BAND_MARGIN_X) // 16 * 16, max(0, y - BAND_MARGIN_Y) // 16 * 16
    return (x0, y0, min(FRAME_W, x + w + BAND_MARGIN_X), min(FRAME_H, y + h + BAND_MARGIN_Y))


def load_frame(path):
    """A saved sample as a full-sensor BGR frame, or None. A band sample is
    put back in place on a black frame, so coordinates stay full-frame."""
    img = cv2.imread(path)
    m = BAND_NAME.search(path)
    if img is None or m is None:
        return img
    x, y = int(m.group(1)), int(m.group(2))
    frame = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
    frame[y:y + img.shape[0], x:x + img.shape[1]] = img
    return frame


class Water:
    def __init__(self, path):
        with open(path) as f:
            cfg = json.load(f)
        self.valid_from = datetime.datetime.strptime(cfg["valid_from"], "%Y-%m-%d %H:%M:%S")
        poly = np.array(cfg["polygon"], np.int32)
        self.polygon = poly
        # Named stretches of water from left to right, by a kite's x position.
        self.zones = cfg.get("zones", [])
        # Named regions that may overlap zones and each other (west beach, the kiddie pool).
        self.areas = load_areas(cfg)
        x, y, w, h = cv2.boundingRect(poly)
        # Pad the region so the median near the edges still sees real pixels.
        self.x0, self.y0 = max(0, x - MEDIAN_K), max(0, y - MEDIAN_K)
        self.x1, self.y1 = min(FRAME_W, x + w + MEDIAN_K), min(FRAME_H, y + h + MEDIAN_K)
        mask = np.zeros((self.y1 - self.y0, self.x1 - self.x0), np.uint8)
        cv2.fillPoly(mask, [poly - [self.x0, self.y0]], 255)
        # Stay a few pixels off the shoreline.
        self.inside = cv2.erode(mask, np.ones((px_odd(5),) * 2, np.uint8)) > 0
        # Recent candidates per cell, fading each frame. Starts empty after a
        # restart, so the first few minutes mark nothing as busy.
        self.heat = np.zeros((mask.shape[0] // BUSY_CELL + 1, mask.shape[1] // BUSY_CELL + 1),
                             np.float32)

    def region(self, frame):
        return frame[self.y0:self.y1, self.x0:self.x1]

    def mark_busy(self, found):
        """Set c["busy"] on candidates in spots that keep coming up, then
        count this frame's candidates into the history."""
        cells = {((c["y"] - self.y0 + c["h"] // 2) // BUSY_CELL,
                  (c["x"] - self.x0 + c["w"] // 2) // BUSY_CELL) for c in found}
        for c in found:
            r = (c["y"] - self.y0 + c["h"] // 2) // BUSY_CELL
            k = (c["x"] - self.x0 + c["w"] // 2) // BUSY_CELL
            c["busy"] = bool(self.heat[max(r - 1, 0):r + 2, max(k - 1, 0):k + 2].max() >= BUSY_LEVEL)
        self.heat *= BUSY_DECAY
        for r, k in cells:
            self.heat[r, k] += 1


def standout(region):
    """Per pixel, how much it stands out from the nearby water; >= 1 is a hit."""
    lab = cv2.cvtColor(region, cv2.COLOR_BGR2LAB)
    d = lab.astype(np.float32) - cv2.medianBlur(lab, MEDIAN_K).astype(np.float32)
    colour = np.sqrt(d[..., 1] ** 2 + d[..., 2] ** 2)
    return np.maximum(colour / COLOUR_T, -d[..., 0] / DARK_T)


def was_there(standout_map):
    """Where something stood out, widened a little for camera shake."""
    return cv2.dilate((standout_map >= 1).astype(np.uint8), np.ones((px_odd(9),) * 2, np.uint8)) > 0


def find(frame, prev, water):
    """Candidates in frame (BGR, full sensor) that weren't in prev, best first.

    Each is a dict with x, y, w, h (full-frame pixels), area, score and busy.
    Call it on consecutive frames with the same Water, which keeps the
    history for busy.
    """
    found = candidates(standout(water.region(frame)), was_there(standout(water.region(prev))), water, split=True)
    water.mark_busy(found)
    return found


def candidates(now, before, water, max_side=MAX_SIDE, split=False, near=None):
    """Blobs that stand out in now (a standout map of water.region) where
    nothing stood out before (a was_there mask from an earlier frame), so
    buoys, moored boats and bits of shore drop out. Best first. Blobs longer
    than max_side pixels are left out before the best are picked.
    split: leave out what stood out before first, so a kite touching the far
    shore, the breakwater or a row of masts isn't joined to it into one big
    blob. near: (x, longest) - left of full-frame x, where the water is
    nearer and kites look bigger, blobs may be up to longest pixels long."""
    hits = (now >= 1) & water.inside
    if split:
        hits &= ~before
    hits = hits.astype(np.uint8)
    # Join the parts of one kite (e.g. yellow and black panels) into one blob.
    hits = cv2.morphologyEx(hits, cv2.MORPH_CLOSE, np.ones((px_odd(5),) * 2, np.uint8))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(hits)
    found = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        longest = near[1] if near and x + w / 2.0 + water.x0 < near[0] else max_side
        if not (MIN_AREA <= area <= MAX_AREA and MIN_SIDE <= min(w, h) and max(w, h) <= longest):
            continue
        blob = labels[y:y + h, x:x + w] == i
        if before[y:y + h, x:x + w][blob].mean() > 0.5:
            continue
        found.append({"x": x + water.x0, "y": y + water.y0, "w": w, "h": h, "area": area,
                      "score": round(float(now[y:y + h, x:x + w][blob].max()), 2)})
    found.sort(key=lambda c: -c["score"])
    return found[:MAX_PER_FRAME]


# What changed. On the far shore's skyline everything stands out all the
# time, so "stands out now but didn't before" never fires there, and a kite
# in front of the buildings merges with them into one big blob. Instead,
# compare each pixel's detail (its colour minus the nearby median, as in
# standout) now with the range of detail around it before: the static
# skyline cancels out, a kite in front of it doesn't, whether it's darker,
# brighter (white kites) or coloured.
SHAKE_PX = px(5)  # a static edge that shifts this much with camera shake doesn't count


def detail(region):
    """Per pixel, LAB colour minus the median of the nearby water."""
    lab = cv2.cvtColor(region, cv2.COLOR_BGR2LAB)
    return lab.astype(np.float32) - cv2.medianBlur(lab, MEDIAN_K).astype(np.float32)


def changed(now, before, shake=SHAKE_PX):
    """Per pixel, how far now's detail is outside the range of detail
    nearby before; >= 1 is a hit."""
    k = np.ones((shake, shake), np.uint8)
    out = np.maximum(now - cv2.dilate(before, k), 0) + np.maximum(cv2.erode(before, k) - now, 0)
    colour = np.sqrt(out[..., 1] ** 2 + out[..., 2] ** 2)
    return np.maximum(colour / COLOUR_T, out[..., 0] / DARK_T)


def stands_out_any(d):
    """Like standout, from a detail map, but brighter counts too."""
    return np.maximum(np.sqrt(d[..., 1] ** 2 + d[..., 2] ** 2) / COLOUR_T, np.abs(d[..., 0]) / DARK_T)


def changed_candidates(now, before, water, max_side=MAX_SIDE, limit=MAX_PER_FRAME):
    """Blobs where detail map now differs from before (detail maps of
    water.region), best first. A blob must also stand out now, so the spot a
    kite just left doesn't count."""
    ch = changed(now, before)
    out_now = stands_out_any(now)
    hits = ((ch >= 1) & water.inside).astype(np.uint8)
    hits = cv2.morphologyEx(hits, cv2.MORPH_CLOSE, np.ones((px_odd(3),) * 2, np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(hits)
    found = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if not (MIN_AREA <= area <= MAX_AREA and MIN_SIDE <= min(w, h) and max(w, h) <= max_side):
            continue
        blob = labels[y:y + h, x:x + w] == i
        if out_now[y:y + h, x:x + w][blob].max() < 1:
            continue
        found.append({"x": x + water.x0, "y": y + water.y0, "w": w, "h": h, "area": area,
                      "score": round(float(ch[y:y + h, x:x + w][blob].max()), 2)})
    found.sort(key=lambda c: -c["score"])
    return found[:limit]


def find_changed(frame, prev, water, max_side=None, limit=200):
    """What changed between two full-sensor frames (the live finder's
    candidates), for the labelling page. max_side defaults to the live rule's."""
    return changed_candidates(detail(water.region(frame)), detail(water.region(prev)), water,
                              LIVE_MAX_LONG if max_side is None else max_side, limit)


# The live rule: what a candidate needs before the model looks at it. How
# much it stands out (score), its size in pixels (area) and its longer side.
LIVE_MIN_SCORE, LIVE_MIN_AREA, LIVE_MIN_LONG = 1.0, px_area(3), px(2)
# No kite seen so far is longer than about 10 px; longer blobs are shimmer
# along the far shore, which the model mistakes for kites.
LIVE_MAX_LONG = px(15)
# Left of the shore zone (the pier and middle zones) the water is nearer
# and kites look bigger (16-32 px long for 16% of the pier kites labelled by
# 7 Dec, first view), so blobs there may be up to px(30) long. The x is the
# shore zone's from_x in water.json.
LIVE_NEAR = (2304, px(30))
# Leave out what stood out before, then join pixels into blobs (candidates'
# split). Without it, 42% of the left-side kites added by hand on /add had
# merged with the far shore, the breakwater, masts or palm fronds into one
# blob too big to be a kite. Together with LIVE_NEAR, on 7 Dec's 585 samples
# the live rule found 76% of the labelled pier kites instead of 31%, middle
# 57% instead of 33%, shore 59% instead of 51%; boxes on things labelled not
# kite rose from 36 to 47. The boat recording was boxed 7% of the time
# instead of 2% (no clips), until the model learns the new candidates (the
# labelling page gets them too). ~1.5-2x the crops per check.
LIVE_SPLIT = True
# How the live detector finds candidates: "changed" (above) or "standout"
# (the first finder, also used for the labelling page's own candidates).
# Back to "standout" after 25 minutes of "changed" live (2026-12-06 18:05-
# 18:31): with no kites out it boxed ~2 things a minute on the far-side
# skyline (P 0.55-0.99, a public clip every minute or two), which the model,
# taught white kites there, can't tell from them yet. The labelling page
# keeps getting the changed finder's likely kites to label; switch back when
# replays show few false boxes.
LIVE_METHOD = "standout"
# With "changed", a detail map is kept every this many seconds (half
# precision, ~3 MB each), so "before" is compare_s to compare_s + this old.
HISTORY_EVERY_S = 3

# Following a kite from check to check. A sighting joins the track whose
# predicted spot is nearest: where it was last seen, moved on at its recent
# speed (over the last TRACK_SPEED_S, at most TRACK_MAX_SPEED px/s so one
# stray sighting can't throw it far). It must be within match_px of that
# spot, plus TRACK_GROW_PX_S for each second the track has been missing,
# since a kite behind a palm or lost in glare can turn meanwhile. A track
# ends once it has been missing TRACK_KEEP_S. After a gap, a sighting the
# model calls a kite only joins a kite track, and the same for not-kites, so
# a lost kite's track doesn't carry on along its rider.
# Before (to 2026-12-07) a sighting had to be within 40 px of where a track
# was last seen, and a track ended after 3 missed checks (~4 s). That day
# 61% of kite tracks were followed within 20 s and 250 px by another, mostly
# the same kite found again (typical gap 9 s, 80 px away). A typical kite
# track was 3 checks long, so few overlapped, and "kites at once" (ntfy,
# Bora) stayed at 2-4 all day while 100-300 kite tracks were logged every
# half hour. Replays (kitecam/train/replay.py): on 4 Dec 16 kite tracks instead
# of 24, kites boxed 50% of the time instead of 46%; 7 Dec about the same
# (37 tracks, 53%); boats 2% as before. Looser settings (10 s, 8 px/s,
# 40 px/s) boxed a little more but hopped 100-225 px to other kites.
# The tracker isn't the main limit on "kites at once": the finder sees no
# kite at all in about half the checks, and rarely more than 2 at a time.
TRACK_KEEP_S = 8
TRACK_GROW_PX_S = px(5)
TRACK_SPEED_S = 4
TRACK_MAX_SPEED = px(15)
# Unseen longer than this, a track counts as having had a gap.
TRACK_GAP_S = 2.5
# A confirmed kite keeps its box while it was seen this recently. In
# seconds, not checks, so it means the same at one or two checks a second
# (it was "in the last two checks" at one a second).
BOX_KEEP_S = 1.5
# A search model spot this close to a rules candidate is that candidate.
SEARCH_SAME_PX = px(12)
# One kite, one box. On the narrower lens a near kite is 40-80 px across,
# more than the rules were tuned for (6-9 px kites), so it often turns up as
# 2-4 pieces (its tips, a stretch of canopy), each a kite to the model, which
# boxed, tracked, counted and clipped it 2-4 times (14 Dec 2026, 16:10-16:18:
# 41 checks with 2+ kite pieces; pieces 1-36 px apart, edge to edge). Kite
# candidates within MERGE_GAP_PX of each other are one candidate, boxed
# around them all, as long as that box stays within MERGE_MAX_PX (a kite's
# size; a rider's wake further below, or a second kite, stays apart).
MERGE_GAP_PX = px(15)
MERGE_MAX_PX = px(40)


def merge_pieces(found, gap=MERGE_GAP_PX, most=MERGE_MAX_PX):
    """Candidates the model calls kites (p >= KITE_P) that sit within gap of
    each other become one: the box around them, the best p and score."""
    kites = [c for c in found if c.get("p", 0) >= KITE_P]
    others = [c for c in found if c.get("p", 0) < KITE_P]
    while True:   # again until nothing joins: a grown box can reach another
        merged = []
        for c in sorted(kites, key=lambda c: -c["p"]):
            for m in merged:
                x0, y0 = min(m["x"], c["x"]), min(m["y"], c["y"])
                x1, y1 = max(m["x"] + m["w"], c["x"] + c["w"]), max(m["y"] + m["h"], c["y"] + c["h"])
                apart = max(max(m["x"], c["x"]) - min(m["x"] + m["w"], c["x"] + c["w"]),
                            max(m["y"], c["y"]) - min(m["y"] + m["h"], c["y"] + c["h"]))
                if apart <= gap and max(x1 - x0, y1 - y0) <= most:
                    m.update(x=x0, y=y0, w=x1 - x0, h=y1 - y0, area=m["area"] + c["area"],
                             score=max(m["score"], c["score"]), pieces=m.get("pieces", 1) + c.get("pieces", 1))
                    break
            else:
                merged.append(dict(c))
        if len(merged) == len(kites):
            return merged + others
        kites = merged


class LiveDetector:
    """Kites in the live picture, checked about once a second.

    Until the trained model exists, a kite is a strong candidate (score at
    least min_score, at least min_area pixels and min_long pixels along its
    longer side) that turns up near the same place in two checks in a row.
    Each frame is compared with one from about compare_s earlier, so anything
    sitting still drops out, while a kite riding along has moved clear by then.

    Tuned on a 4-minute recording with several kites (2026-12-04 15:55): the
    first rule (score 6, 30 s) boxed kites 20% of the time; this one 32%, and
    all 17 of its tracks were kites. The size limit drops most riders (dark
    dots, 2x3 px); faint kites score 5-6 on an overcast day.

    With a trained model (model_path, see KiteModel), each strong candidate's
    crop also gets P(kite), and a track only counts as a kite while its crops
    average at least KITE_P. That drops the dinghy sails, hulls and masts the
    rule alone lets through on light-wind days. The model file is reloaded
    when it changes; without one, the rule alone decides.

    With the model doing that, the rule was loosened from score 5, area 10,
    long side 5 to 4, 6, 4 (2026-12-06, kitecam/train/replay.py): on the
    kite recording kites were boxed 51% of the time instead of 45%, with two
    more faint kites, and a 3-minute boat recording gained only a box lasting
    a second or two. Score 3 found more faint kites but boxed a blob on the
    sandbar for 5% of the boat recording.

    The same evening far-side kites were out, mostly white ones flying
    against the far shore, whose dark edges score only 3-4. Loosened again to
    score 2, area 4, long side 3-15: replaying a 4-minute recording of them
    (2026-12-06 16:42), kites were boxed 11% of the time instead of 1%; the
    4 Dec recording 53% (from 51%), the boat recording 3% (from 1%, a blob on
    the sandbar line, no clips). Without the 15 px cap, shimmer along the far
    shore got boxed too. With no score limit at all, boats were boxed 11% of
    the time for no more kites.

    That still missed white kites against the far shore's skyline: of 24 the
    user added by hand, the standout finder found none (merged with the
    buildings, or "was there" because the skyline always stands out). Since
    2026-12-06 evening, at the user's call, candidates are what changed
    (method "changed"): on the replays kites were boxed 76% of the time on
    4 Dec (from 50%) and 51% on the white-kite recording (from 6%), but palm
    fronds, moored yachts and dark bits by dinghy sails were boxed 30% of the
    boat recording, until the model learns them (the labelling page gets
    these candidates too). About 20-30 crops per check instead of 2-4.

    The camera now runs 2 stops darker (webcam/app.py EXPOSURE_EV), so kites
    stand out less, and the score went from 2 to 1.5 (2026-12-07). On a 5-
    minute kite recording at the new exposure, kites were boxed 32% of the
    time instead of 24%; most of the 7 added tracks were kites, one a lamp
    post. The boat recording (old exposure) went from 1% to 5%, with one clip
    of a sail's edge. Score 1 boxed kites 39% but boats 7%, with ~10 crops a
    check.

    Loosened a little more, at the user's request, to score 1.25, area 3,
    long side 2: with the model retrained that morning, the same recording
    went from 36% to 44% (the added tracks mostly small far kites), the boat
    recording from 1% to 3% (one far-skyline track), ~8 crops a check.
    Then, again at the user's request, score 1, the floor (standout's own
    cut-off: 0.75 changes nothing): with the next retrained model, 57% to
    61% (the added tracks a mix of far kites and clutter among the moored
    yachts), boats unchanged at 7%, ~11 crops a check.
    """

    def __init__(self, water_path, min_score=LIVE_MIN_SCORE, compare_s=15, min_area=LIVE_MIN_AREA,
                 min_long=LIVE_MIN_LONG, max_long=LIVE_MAX_LONG, match_px=px(40), model_path=None,
                 method=LIVE_METHOD, keep_s=TRACK_KEEP_S, grow_px_s=TRACK_GROW_PX_S, max_speed=TRACK_MAX_SPEED,
                 split=LIVE_SPLIT, near=LIVE_NEAR, search=None, merge=True, search_only=False):
        self.water_path = water_path
        self.search = search   # search.Search, or None for the rules alone
        self.search_only = search_only
        self.merge = merge     # one kite, one box (merge_pieces)
        self.now = 0.0
        self.method = method
        self.min_score, self.compare_s, self.match_px = min_score, compare_s, match_px
        self.keep_s, self.grow_px_s, self.max_speed = keep_s, grow_px_s, max_speed
        self.split, self.near = split, near
        self.min_area, self.min_long, self.max_long = min_area, min_long, max_long
        self.water, self.water_mtime = None, None
        self.model_path, self.model, self.model_mtime = model_path, None, None
        self.history = collections.deque()   # (time, was_there mask)
        self.tracks = []
        self.ended = []    # tracks that finished in the last update, with their path

    def _load_model(self):
        if not self.model_path:
            return
        mtime = os.path.getmtime(self.model_path) if os.path.exists(self.model_path) else None
        if mtime != self.model_mtime:
            self.model_mtime = mtime
            self.model = KiteModel.load(self.model_path)
            print("kite model: %s" % (self.model_path if self.model else "none, rule only"), flush=True)

    def update(self, frame, now):
        """Check one full-sensor BGR frame taken at time now (seconds).
        Returns False while the active finder collects its reference frames."""
        self._load_model()
        mtime = os.path.getmtime(self.water_path)
        self.ended = []
        if mtime != self.water_mtime:
            # New water area (camera moved): start over.
            self.water, self.water_mtime = Water(self.water_path), mtime
            self.history.clear()
            self.tracks = []
        self.now = now
        spots = []
        if self.search is not None:
            # It keeps its own minute of history, so it runs on every check.
            try:
                spots = self.search.spots(frame, now, self.water)
            except Exception as e:
                print("search model off: %s" % e, flush=True)
                self.search = None

        if self.search_only and self.search is not None:
            if self.search.last is None:
                return False  # GPU search is still warming up
            strong = []
        else:
            strong = self._rule_candidates(frame, now)
            if strong is None:
                return False

        # In combined mode, add the search spots the rules did not offer.
        for cx, cy, s in spots:
            if all(abs(c["x"] + c["w"] / 2.0 - cx) > SEARCH_SAME_PX or abs(c["y"] + c["h"] / 2.0 - cy) > SEARCH_SAME_PX
                   for c in strong):
                strong.append({"x": cx - px(3), "y": cy - px(3), "w": px(6), "h": px(6), "area": px_area(36),
                               "score": 0.0, "search": round(s, 3)})
        if self.model is not None and strong:
            # Centred like the labelling page's crops, which the model learned from.
            crops = [crop(frame, c["x"] + c["w"] // 2, c["y"] + c["h"] // 2) for c in strong]
            for c, p in zip(strong, self.model.p_kite(crops)):
                c["p"] = round(p, 3)
            if self.merge:
                strong = merge_pieces(strong)
        self._track(strong, now)
        return True

    def _rule_candidates(self, frame, now):
        """Strong CPU proposals, or None until a reference frame is available."""
        region = self.water.region(frame)
        if self.method == "changed":
            current = detail(region)
            keep, every = current.astype(np.float16), HISTORY_EVERY_S
        else:
            current = standout(region)
            keep, every = was_there(current), 0
        # Keep the newest entry that is at least compare_s old, plus newer ones.
        while len(self.history) >= 2 and self.history[1][0] <= now - self.compare_s:
            self.history.popleft()
        before = self.history[0][1] if self.history and self.history[0][0] <= now - self.compare_s else None
        if not self.history or now - self.history[-1][0] >= every:
            self.history.append((now, keep))
        if before is None:
            return None

        if self.method == "changed":
            found = changed_candidates(current, before.astype(np.float32), self.water, self.max_long)
        else:
            found = candidates(current, before, self.water, self.max_long, self.split, self.near)
        return [c for c in found if c["score"] >= self.min_score and c["area"] >= self.min_area
                and max(c["w"], c["h"]) >= self.min_long]

    def _expect(self, t, now):
        """Where track t should be now, and how far from there a sighting may be."""
        dt = now - t["last"]
        vx, vy = t["v"]
        missing = max(0.0, dt - TRACK_GAP_S / 2)
        return t["cx"] + vx * dt, t["cy"] + vy * dt, self.match_px + self.grow_px_s * missing

    def _speed(self, path):
        """Pixels per second across and down, over the last TRACK_SPEED_S."""
        recent = [p for p in path if p[0] >= path[-1][0] - TRACK_SPEED_S]
        a, b = recent[0], recent[-1]
        dt = b[0] - a[0]
        if dt < 1.0 or not self.max_speed:
            return 0.0, 0.0
        cap = self.max_speed

        def v(d):
            return max(-cap, min(cap, d / dt))
        return v(b[1] + b[3] / 2.0 - a[1] - a[3] / 2.0), v(b[2] + b[4] / 2.0 - a[2] - a[4] / 2.0)

    @staticmethod
    def _same_kind(t, c):
        """Across a gap, kite only joins kite and not-kite only not-kite."""
        tp = track_p(t)
        if tp is None or "p" not in c:
            return True
        return (tp >= KITE_P) == (c["p"] >= KITE_P)

    def _track(self, found, now):
        pairs = []
        for i, t in enumerate(self.tracks):
            ex, ey, reach = self._expect(t, now)
            gap = now - t["last"] > TRACK_GAP_S
            for j, c in enumerate(found):
                dx, dy = c["x"] + c["w"] / 2.0 - ex, c["y"] + c["h"] / 2.0 - ey
                if abs(dx) <= reach and abs(dy) <= reach and (not gap or self._same_kind(t, c)):
                    pairs.append((dx * dx + dy * dy, i, j))
        # Nearest pairs first, each track and each sighting used once.
        track_of = {}
        used = set()
        for _, i, j in sorted(pairs):
            if i not in used and j not in track_of:
                track_of[j] = i
                used.add(i)
        for t in self.tracks:
            t["seen"] = False
        old = list(self.tracks)
        for j, c in enumerate(found):
            if j in track_of:
                t = old[track_of[j]]
            else:
                t = {"hits": 0, "first": now, "path": []}
                self.tracks.append(t)
            cx, cy = c["x"] + c["w"] / 2.0, c["y"] + c["h"] / 2.0
            t.update(c, cx=cx, cy=cy, hits=t["hits"] + 1, misses=0, seen=True, last=now)
            t["path"].append((now, c["x"], c["y"], c["w"], c["h"], c["score"])
                             + ((c["p"],) if "p" in c else ()))
            t["v"] = self._speed(t["path"])
        for t in self.tracks:
            if not t["seen"]:
                t["misses"] += 1
        kept = []
        for t in self.tracks:
            (kept if now - t["last"] <= self.keep_s else self.ended).append(t)
        self.tracks = kept

    def kites(self):
        """Confirmed kites: seen at least twice, the last time within
        BOX_KEEP_S, and (with a model) looking like a kite on average."""
        return [self._box(t) for t in self.tracks
                if t["hits"] >= 2 and self.now - t["last"] <= BOX_KEEP_S and is_kite(t)]

    def maybe(self):
        """For the preview: strong candidates seen once so far, and tracks
        the model turned down."""
        return [self._box(t) for t in self.tracks
                if t["misses"] == 0 and (t["hits"] == 1 or not is_kite(t))]

    @staticmethod
    def _box(t):
        return {"x": t["x"], "y": t["y"], "w": t["w"], "h": t["h"], "score": t["score"], "p": track_p(t)}


# The trained kite model (kitecam/train/train.py), on the Jetson only: model
# files stay out of git. Copying a new file over it is picked up live.
MODEL_PATH = os.environ.get("KITECAM_MODEL", "/srv/kitecam/models/kite.onnx")
# A track is a kite while its crops average at least this P(kite).
KITE_P = 0.5


def prep(crops):
    """The model's input from square uint8 BGR crops (CUT, or CROP for older
    ones): each shrunk to CROP x CROP, then float32 NCHW, each crop minus its
    own median colour (the water), so the model sees what stands out rather
    than the day's light or colour cast. Training uses this same function."""
    x = np.asarray([c if c.shape[0] == CROP else cv2.resize(c, (CROP, CROP), interpolation=cv2.INTER_AREA)
                    for c in crops], np.float32)
    x -= np.median(x.reshape(len(x), -1, 3), axis=1)[:, None, None, :]
    return np.ascontiguousarray((x / 64.0).transpose(0, 3, 1, 2))


class CropModel:
    """Binary crop classifier exported by train.py, run through OpenCV."""

    def __init__(self, path):
        self.net = cv2.dnn.readNetFromONNX(path)

    @classmethod
    def load(cls, path):
        """The model, or None when the file is missing or unreadable."""
        if not os.path.exists(path):
            return None
        try:
            return cls(path)
        except cv2.error as e:
            print("crop model %s not loaded: %s" % (path, e), flush=True)
            return None

    def p_positive(self, crops):
        self.net.setInput(prep(crops))
        return [float(p) for p in self.net.forward()[:, 1]]


class KiteModel(CropModel):
    def p_kite(self, crops):
        return self.p_positive(crops)


def track_p(track):
    """Average P(kite) over a track's sightings, or None without a model."""
    ps = [pt[6] for pt in track["path"] if len(pt) > 6]
    return round(sum(ps) / len(ps), 3) if ps else None


def is_kite(track, threshold=KITE_P):
    """A kite by the model (at least threshold on average), or any track
    without a model."""
    p = track_p(track)
    return p is None or p >= threshold


def load_areas(cfg):
    """Named areas, in the order they're listed. One marked "rest" is the water
    in no other area: its polygon is the water's, with "minus" the others, and
    "label" a spot inside it to write its name (it has no outline of its own)."""
    drawn = [np.array(a["polygon"], np.int32) for a in cfg.get("areas", []) if not a.get("rest")]
    water = np.array(cfg["polygon"], np.int32)
    areas = []
    for a in cfg.get("areas", []):
        if not a.get("rest"):
            areas.append({"name": a["name"], "polygon": np.array(a["polygon"], np.int32)})
            continue
        x, y, w, h = cv2.boundingRect(water)
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [water - [x, y]], 255)
        for poly in drawn:
            cv2.fillPoly(mask, [poly - [x, y]], 0)
        # Its name goes at its centre, or the middle of its widest row if the centre falls outside it.
        m = cv2.moments(mask, True)
        lx, ly = int(m["m10"] / max(m["m00"], 1)), int(m["m01"] / max(m["m00"], 1))
        if not mask[ly, lx]:
            ly = int(np.argmax(mask.sum(axis=1)))
            lx = int(np.flatnonzero(mask[ly]).mean())
        areas.append({"name": a["name"], "polygon": water, "minus": drawn, "label": (x + lx, y + ly)})
    return areas


def areas_of(x, y, areas):
    """Names of the areas containing full-frame (x, y); may be several or none."""
    def inside(poly):
        return cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0
    return [a["name"] for a in areas if inside(a["polygon"]) and not any(inside(m) for m in a.get("minus", []))]


# Kites travel. Masts on moored yachts sway in a strong wind and the model
# can be sure they're kites (0.94-1.0 on 2026-12-07), but they stay put. So
# a track only gets a clip, or counts on the public strip, in ntfy and for
# Bora, if its centre ranged at least MIN_MOVE_PX across or up and down. On
# that morning's 118 clips, 10 px dropped 7 (4 still masts, a blob on the
# skyline, two unclear) and kept both slow kites checked (13 and 21 px).
# Tracks that hop between neighbouring masts (14-22 px) get through;
# labelling them is the fix for those. Live boxes don't wait for this.
MIN_MOVE_PX = px(10)


def moved(path):
    """How far a track's centre ranged, in full-frame pixels: the larger of
    its spread across and its spread up and down. path: rows of
    (time, x, y, w, h, ...), as tracks have them and tracks.db logs them."""
    xs = [p[1] + p[3] / 2.0 for p in path]
    ys = [p[2] + p[4] / 2.0 for p in path]
    return max(max(xs) - min(xs), max(ys) - min(ys))


def zone_of(x, zones):
    """Name of the zone containing full-frame x, or None."""
    for z in zones:
        if z["from_x"] <= x < z["to_x"]:
            return z["name"]
    return None


def crop(frame, cx, cy, size=CUT):
    """size x size pixels centred on (cx, cy), kept inside the frame."""
    x0 = min(max(cx - size // 2, 0), frame.shape[1] - size)
    y0 = min(max(cy - size // 2, 0), frame.shape[0] - size)
    return frame[y0:y0 + size, x0:x0 + size]
