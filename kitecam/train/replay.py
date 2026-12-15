#!/usr/bin/env python
"""Replay recordings or the all-day video through the live detector, to
compare rule settings or models before changing them live.

Runs on the laptop: mise run replay [SOURCE ...] (mise.toml at the repo
root). --sheets DIR also saves pictures; --model twice or more compares
models under the live rule; --clips lists every clip the public page would
get, by webcam/app.py's rules. A source is either

- a /stream recording folder, as `mise run sync` copies to
  ~/kitecam-data/recordings: frames NNNN.jpg of the public view at 2 fps and
  optionally times.txt with each frame's time in seconds. With no sources,
  every folder there is replayed. The green public boxes were drawn on the
  stream; they are painted out and never count as standing out (a green kite
  under one would be missed too).
- an hour of the all-day video (webcam/app.py's Recorder): an
  HHMMSS_band_X_Y.h265 next to its .txt of frame times, as
  `mise run video DAY` copies to ~/kitecam-data/video/DAY, or such a day
  folder for every hour in it. --from and --to (HH:MM) pick a stretch of the
  day. The video is the raw band the detector saw, so nothing is painted out.

The model is ~/kitecam-data/models/kite.onnx, the one `mise run train` writes.

Video from before the narrower lens (13 Dec 2026) and the /stream
recordings show the first view: finder's sizes (VIEW_SCALE) no longer fit
them, so only new-lens video gives numbers that mean anything now.

For each source and setting it prints how much of the time a kite was
boxed, the kite tracks, clips and turned-down tracks, and how many crops the
model scored per check. Kite tracks a setting adds or loses compared with the
first setting are listed; --sheets saves a picture of each, to check by eye,
and with --kites a picture of every kite track (on a day nobody was out,
every one is a false box). Use a kite day and a boat day: a looser rule that
boxes more kites can box more boats too. Days the model was trained on look
better here than a new day would.
"""
import argparse
import bisect
import glob
import hashlib
import os
import re
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import finder  # noqa: E402
import notify  # noqa: E402

WATER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "water.json")
# The public view in the full frame: the first view's, which the /stream
# recordings show, and the narrower lens's (webcam/app.py's CROP_W, CROP_H).
VIEW_X, VIEW_Y, VIEW_W, VIEW_H = 520, 960, 1360, 365
VIDEO_VIEW = (175, 782, 3197, 1593)
VIDEO_NAME = re.compile(r"_band_(\d+)_(\d+)\.h265$")
# Every frame of the ~2 fps video. Live checks are ~1.5 s apart on the
# narrower lens (CPU time), so a replay sees somewhat more than live did.
CHECK_S = 0.45
GAP_S = 2.5                       # a track unseen this long, then seen again: a gap it bridged
# webcam/app.py's clip rules; keep them in step. A clip needs CLIP_MIN_HITS
# sightings over CLIP_MIN_S, P >= CLIP_MIN_P, half its path in the public
# view and finder.MIN_MOVE_PX of movement, and one kite gets one clip per
# CLIP_SAME_KITE_S (a track starting within CLIP_CHAIN_S and CLIP_CHAIN_PX
# of where another ended is the same kite).
CLIP_MIN_HITS, CLIP_MIN_S, CLIP_MIN_P = 4, 3.0, 0.9
CLIP_CHAIN_S, CLIP_CHAIN_PX, CLIP_SAME_KITE_S = 30, finder.px(200), 180

# The first is the comparison for the others. kite_p is the bar for a box
# (finder.KITE_P); clips keep their own.
LIVE = dict(min_score=finder.LIVE_MIN_SCORE, min_area=finder.LIVE_MIN_AREA,
            min_long=finder.LIVE_MIN_LONG, max_long=finder.LIVE_MAX_LONG)
SETTINGS = [
    ("live", LIVE),
    ("before 7 Dec 18:00", dict(LIVE, keep_s=2.5, grow_px_s=0, max_speed=0, split=False, near=None)),
]


def when(t):
    """A frame time for people: the clock time for the video's Unix times,
    seconds from the start for a recording without times.txt."""
    return time.strftime("%H:%M:%S", time.localtime(t)) if t > 1e9 else "%.0f s" % t


class Recording:
    """A /stream recording folder: the public view, boxes burnt in."""

    def __init__(self, folder):
        self.name = os.path.basename(os.path.normpath(folder))
        files = sorted(glob.glob(os.path.join(folder, "*.jpg")))
        times_txt = os.path.join(folder, "times.txt")
        if os.path.exists(times_txt):
            with open(times_txt) as f:
                times = [float(line) for line in f]
        else:
            times = [i * 0.5 for i in range(len(files))]
        self.seq = list(zip(times, files))
        h, w = cv2.imread(files[0]).shape[:2] if files else (VIEW_H, VIEW_W)
        self.view = (VIEW_X, VIEW_Y, VIEW_X + w, VIEW_Y + h)

    def __str__(self):
        return self.name

    def frames(self):
        """(time, full frame, mask of painted-out pixels) for each frame."""
        for t, path in self.seq:
            yield (t,) + self.full_frame(path)

    @staticmethod
    def full_frame(path):
        """A recorded frame back in place on a black full frame, its burnt-in
        boxes and labels painted out. Static things (black edges, palms) never
        count, because they were there 15 s earlier too."""
        view = cv2.imread(path)
        g = view.astype(np.int16)
        green = (g[..., 1] > 110) & (g[..., 1] - np.maximum(g[..., 0], g[..., 2]) > 25)
        green = cv2.dilate(green.astype(np.uint8), np.ones((7, 7), np.uint8))
        if green.any():
            view = cv2.inpaint(view, green, 3, cv2.INPAINT_TELEA)
        h, w = view.shape[:2]
        frame = np.zeros((finder.FRAME_H, finder.FRAME_W, 3), np.uint8)
        frame[VIEW_Y:VIEW_Y + h, VIEW_X:VIEW_X + w] = view
        mask = np.zeros(frame.shape[:2], bool)
        mask[VIEW_Y:VIEW_Y + h, VIEW_X:VIEW_X + w] = green > 0
        return frame, mask

    def pictures(self, times):
        """{t: (picture, x, y)}: the frame nearest each time, and where its
        top-left corner sits in the full frame."""
        out = {}
        for t in times:
            path = min(self.seq, key=lambda s: abs(s[0] - t))[1]
            out[t] = (cv2.imread(path), VIEW_X, VIEW_Y)
        return out


class Video:
    """An hour of the all-day video: the raw band, as the detector saw it.
    start and end are HH:MM on the video's day, or None."""

    def __init__(self, path, start=None, end=None):
        m = VIDEO_NAME.search(path)
        self.path, self.x, self.y = path, int(m.group(1)), int(m.group(2))
        self.name = os.path.basename(path)[:-len(".h265")]
        with open(path[:-len(".h265")] + ".txt") as f:
            self.times = [float(line) for line in f if line.strip()]
        day = time.strftime("%Y-%m-%d ", time.localtime(self.times[0])) if self.times else None

        def clock(hhmm):
            return time.mktime(time.strptime(day + hhmm, "%Y-%m-%d %H:%M")) if hhmm and day else None
        self.start, self.end = clock(start), clock(end)
        self.view = VIDEO_VIEW

    def __str__(self):
        picked = self.picked()
        return "%s, %s-%s, %d frames" % (self.name, when(picked[0]), when(picked[-1]), len(picked)) \
            if picked else self.name + ", nothing in that time"

    def picked(self):
        return [t for t in self.times if (self.start is None or t >= self.start)
                and (self.end is None or t < self.end)]

    def _decode(self):
        """(time, band) for each frame between start and end. Every frame is
        decoded (the frames between keyframes need the ones before)."""
        cap = cv2.VideoCapture(self.path, cv2.CAP_FFMPEG)
        try:
            for t in self.times:
                if self.end is not None and t >= self.end:
                    break
                ok, band = cap.read()
                if not ok:
                    break   # a file still being written ends mid-frame
                if self.start is None or t >= self.start:
                    yield t, band
        finally:
            cap.release()

    def frames(self):
        """(time, full frame, None) for each frame. The full frame is reused:
        the detector keeps nothing of it between checks."""
        frame = np.zeros((finder.FRAME_H, finder.FRAME_W, 3), np.uint8)
        for t, band in self._decode():
            frame[self.y:self.y + band.shape[0], self.x:self.x + band.shape[1]] = band
            yield t, frame, None

    def pictures(self, times):
        """{t: (picture, x, y)} as Recording.pictures, in one pass."""
        want = sorted(set(times))
        out = {}
        for t, band in self._decode():
            i = bisect.bisect_left(want, t - 0.3)
            while i < len(want) and want[i] <= t + 0.3:
                if want[i] not in out or abs(want[i] - t) < abs(want[i] - out[want[i]][3]):
                    out[want[i]] = (band, self.x, self.y, t)
                i += 1
        return {t: v[:3] for t, v in out.items()}


def sources(paths, start, end):
    for path in paths:
        if path.endswith(".h265"):
            yield Video(path, start, end)
        elif glob.glob(os.path.join(path, "*.h265")):
            for p in sorted(glob.glob(os.path.join(path, "*.h265"))):
                v = Video(p, start, end)
                if v.picked():
                    yield v
        elif os.path.isdir(path):
            yield Recording(path)


class Replay:
    def __init__(self):
        self.mask = None   # painted-out box pixels of the current frame, full-frame
        self.detector = None
        self._standout, self._changed = finder.standout, finder.changed
        finder.standout, finder.changed = self.standout, self.changed

    def standout(self, region):
        out = self._standout(region)
        if self.mask is not None:
            w = self.detector.water
            out[self.mask[w.y0:w.y1, w.x0:w.x1]] = 0
        return out

    def changed(self, now, before, *args, **kwargs):
        out = self._changed(now, before, *args, **kwargs)
        if self.mask is not None:
            w = self.detector.water
            out[self.mask[w.y0:w.y1, w.x0:w.x1]] = 0
        return out

    def run(self, source, model, setting):
        setting = dict(setting)
        bar = setting.pop("kite_p", finder.KITE_P)
        track_p = finder.track_p
        finder.is_kite = lambda t, threshold=bar: track_p(t) is None or track_p(t) >= threshold
        self.detector = det = finder.LiveDetector(WATER, model_path=model, **setting)
        vx0, vy0, vx1, vy1 = source.view

        def in_view(x, y):
            return vx0 <= x < vx1 and vy0 <= y < vy1

        ended, checks, boxed, scored, last = [], 0, 0, 0, None
        for t, frame, self.mask in source.frames():
            if last is not None and t - last < CHECK_S:
                continue
            last = t
            if det.update(frame, t):
                checks += 1
                scored += sum(1 for tr in det.tracks if tr["misses"] == 0)
                boxed += any(in_view(k["x"] + k["w"] / 2, k["y"] + k["h"] / 2) for k in det.kites())
            ended += det.ended
        ended += det.tracks  # still going when the recording stops
        tracks = []
        for tr in ended:
            if tr["hits"] < 2:
                continue
            n_in_view = sum(in_view(p[1] + p[3] / 2, p[2] + p[4] / 2) for p in tr["path"])
            tracks.append({"first": tr["first"], "last": tr["last"], "hits": tr["hits"],
                           "p": finder.track_p(tr), "path": tr["path"], "kite": finder.is_kite(tr),
                           "in_view": 2 * n_in_view >= len(tr["path"])})
        return {"checks": checks, "boxed": boxed, "scored": scored, "tracks": tracks}


def clips(tracks, clip_p=CLIP_MIN_P):
    """The tracks that would get a public clip, in the order they ended."""
    chains, out = [], []   # chains: [end time, end x, end y, last clip time] per kite
    for t in sorted(tracks, key=lambda t: t["last"]):
        path = t["path"]
        if not (t["hits"] >= CLIP_MIN_HITS and path[-1][0] - path[0][0] >= CLIP_MIN_S and (t["p"] or 0) >= clip_p
                and t["in_view"] and finder.moved(path) >= finder.MIN_MOVE_PX):
            continue
        first, last = path[0], path[-1]
        sx, sy = first[1] + first[3] / 2.0, first[2] + first[4] / 2.0
        end = [last[0], last[1] + last[3] / 2.0, last[2] + last[4] / 2.0]
        chains[:] = [c for c in chains if last[0] - c[0] <= CLIP_SAME_KITE_S + CLIP_CHAIN_S]
        same = next((c for c in chains if 0 <= first[0] - c[0] <= CLIP_CHAIN_S
                     and abs(sx - c[1]) <= CLIP_CHAIN_PX and abs(sy - c[2]) <= CLIP_CHAIN_PX), None)
        if same is None:
            chains.append(end + [last[0]])
        else:
            same[:3] = end
            if last[0] - same[3] < CLIP_SAME_KITE_S:
                continue
            same[3] = last[0]
        out.append(t)
    return out


def same_kite(a, b, px=25):
    """Do two tracks share a check within px pixels?"""
    at = {p[0]: (p[1] + p[3] / 2, p[2] + p[4] / 2) for p in a["path"]}
    return any(p[0] in at and abs(at[p[0]][0] - p[1] - p[3] / 2) <= px
               and abs(at[p[0]][1] - p[2] - p[4] / 2) <= px for p in b["path"])


def sheet(source, tracks, out_path):
    """First, middle and last sighting of each track, about 2x, the box in red."""
    s = max(80, finder.px(48))   # the square cut around a sighting
    picks = [(i, t["path"][j]) for i, t in enumerate(tracks)
             for j in sorted({0, len(t["path"]) // 2, len(t["path"]) - 1})]
    pictures = source.pictures([p[0] for _, p in picks])
    tiles = []
    for i, p in picks:
        view, ox, oy = pictures[p[0]]
        cx, cy = p[1] + p[3] // 2 - ox, p[2] + p[4] // 2 - oy
        x0 = min(max(cx - s // 2, 0), view.shape[1] - s)
        y0 = min(max(cy - s // 2, 0), view.shape[0] - s)
        img = cv2.resize(view[y0:y0 + s, x0:x0 + s], (240, 240), interpolation=cv2.INTER_AREA)
        k = 240.0 / s
        bx, by = int((p[1] - ox - x0) * k), int((p[2] - oy - y0) * k)
        cv2.rectangle(img, (bx - 6, by - 6), (bx + int(p[3] * k) + 6, by + int(p[4] * k) + 6), (0, 0, 255), 1)
        cv2.rectangle(img, (0, 214), (240, 240), (0, 0, 0), -1)
        text = "#%d %s %dx%d s%.1f" % (i, when(p[0]), p[3], p[4], p[5]) + (" p%.2f" % p[6] if len(p) > 6 else "")
        cv2.putText(img, text, (4, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(img)
    blank = np.zeros_like(tiles[0])
    rows = [np.hstack(tiles[k:k + 6] + [blank] * (6 - len(tiles[k:k + 6]))) for k in range(0, len(tiles), 6)]
    cv2.imwrite(out_path, np.vstack(rows))


def file_name(*parts):
    return "_".join("".join(c if c.isalnum() else "_" for c in part) for part in parts) + ".png"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    data = os.path.expanduser("~/kitecam-data")
    ap.add_argument("sources", nargs="*",
                    help="recording folders, .h265 hours of the all-day video or day folders of them"
                         " (default: every folder in --recordings)")
    ap.add_argument("--recordings", default=os.path.join(data, "recordings"))
    ap.add_argument("--model", action="append",
                    help="the kite model (default ~/kitecam-data/models/kite.onnx); give it twice or more"
                         " to compare models under the live rule instead of comparing settings")
    ap.add_argument("--from", dest="start", metavar="HH:MM", help="video only: start at this time of day")
    ap.add_argument("--to", dest="end", metavar="HH:MM", help="video only: stop at this time of day")
    ap.add_argument("--sheets", help="save a picture of each added or lost kite track in this folder")
    ap.add_argument("--kites", action="store_true", help="with --sheets, also every kite track of each run")
    ap.add_argument("--clips", action="store_true",
                    help="list every clip the public page would get (with --sheets, a picture of them too)")
    ap.add_argument("--clip-p", type=float, default=CLIP_MIN_P, help="the clips' P bar (webcam/app.py CLIP_MIN_P)")
    args = ap.parse_args()
    if args.sheets:
        os.makedirs(args.sheets, exist_ok=True)
    models = args.model or [os.path.join(data, "models", "kite.onnx")]
    if len(models) > 1:
        def md5(path):
            with open(path, "rb") as f:
                return hashlib.md5(f.read()).hexdigest()[:8]
        runs = [("%s %s" % (os.path.basename(m), md5(m)), m, LIVE) for m in models]
    else:
        runs = [(label, models[0], setting) for label, setting in SETTINGS]
    paths = args.sources or [os.path.join(args.recordings, name) for name in sorted(os.listdir(args.recordings))]

    replay = Replay()
    for source in sources(paths, args.start, args.end):
        print(source, flush=True)
        base = None
        for label, model, setting in runs:
            r = replay.run(source, model, setting)
            kites = [t for t in r["tracks"] if t["kite"]]
            # Kites out at once, counted as ntfy and Bora count them.
            counted = [(t["first"], t["last"]) for t in r["tracks"]
                       if t["hits"] >= notify.MIN_HITS and (t["p"] or 0) >= max(notify.MIN_P, finder.KITE_P)
                       and finder.moved(t["path"]) >= finder.MIN_MOVE_PX]
            lengths = sorted(t["hits"] for t in kites) or [0]
            gaps = sum(1 for t in kites for a, b in zip(t["path"], t["path"][1:]) if b[0] - a[0] > GAP_S)
            print("  %-20s kite boxed %3.0f%% of %d checks, kite tracks %2d (median %d checks, %d gaps bridged),"
                  " at once %d, clips %2d, turned down %2d, crops/check %.1f"
                  % (label, 100.0 * r["boxed"] / max(r["checks"], 1), r["checks"], len(kites),
                     lengths[len(lengths) // 2], gaps, notify.peak(counted),
                     len(clips(r["tracks"], args.clip_p)), len(r["tracks"]) - len(kites),
                     r["scored"] / max(r["checks"], 1)), flush=True)
            if args.clips:
                shown = clips(r["tracks"], args.clip_p)
                for i, t in enumerate(shown):
                    p = t["path"][0]
                    print("      clip #%d: %s, %d s, %d hits, P %.2f, from x %d y %d"
                          % (i, when(t["first"]), t["last"] - t["first"], t["hits"], t["p"] or 0, p[1], p[2]))
                if shown and args.sheets:
                    sheet(source, shown, os.path.join(args.sheets, file_name(source.name, label, "clips")))
            if args.sheets and args.kites and kites:
                sheet(source, kites, os.path.join(args.sheets, file_name(source.name, label, "kites")))
            if base is None:
                base = kites
                continue
            added = [t for t in kites if not any(same_kite(t, b) for b in base)]
            lost = [b for b in base if not any(same_kite(b, t) for t in kites)]
            for what, ts in (("adds", added), ("loses", lost)):
                for i, t in enumerate(ts):
                    p = t["path"][0]
                    print("      %s #%d: %s to %s, %d hits, P %.2f, from x %d y %d"
                          % (what, i, when(t["first"]), when(t["last"]), t["hits"], t["p"] or 0, p[1], p[2]))
                if ts and args.sheets:
                    sheet(source, ts, os.path.join(args.sheets, file_name(source.name, label, what)))


if __name__ == "__main__":
    main()
