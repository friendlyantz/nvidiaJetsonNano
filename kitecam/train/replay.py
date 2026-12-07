#!/usr/bin/env python
"""Replay /stream recordings through the live detector, to compare rule
settings before changing them live.

Runs on the laptop: mise run replay (mise.toml at the repo root), or
python replay.py --sheets DIR to also save pictures. It reads the recordings
that `mise run sync` copies to ~/kitecam-data/recordings: one folder each,
frames NNNN.jpg of the public view at 2 fps and optionally times.txt with each
frame's time in seconds. The model is ~/kitecam-data/models/kite.onnx, the
one `mise run train` writes.

For each recording and setting it prints how much of the time a kite was
boxed, the kite tracks, clips and turned-down tracks, and how many crops the
model scored per check. Kite tracks a setting adds or loses compared with the
first setting are listed; --sheets saves a picture of each, to check by eye.
Use a kite day and a boat day: a looser rule that boxes more kites can box
more boats too. Both days so far were in the model's training, so its part
looks better here than on a new day.

The stream had the green public boxes drawn on it. They are painted out and
never count as standing out (a green kite under one would be missed too).
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import finder  # noqa: E402
import notify  # noqa: E402

WATER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "water.json")
# Where the recorded public view starts in the full frame (webcam/app.py's
# CROP_W and CROP_H when the recordings were made).
VIEW_X, VIEW_Y = 520, 960
CHECK_S = 0.95                    # the live loop checks about once a second
CLIP_MIN_HITS, CLIP_MIN_P = 4, 0.7  # as in webcam/app.py
GAP_S = 2.5                       # a track unseen this long, then seen again: a gap it bridged

# The first is the comparison for the others. kite_p is the bar for a box
# (finder.KITE_P); clips keep their own.
LIVE = dict(min_score=finder.LIVE_MIN_SCORE, min_area=finder.LIVE_MIN_AREA,
            min_long=finder.LIVE_MIN_LONG, max_long=finder.LIVE_MAX_LONG)
SETTINGS = [
    ("live", LIVE),
    ("before 7 Dec 18:00", dict(LIVE, keep_s=2.5, grow_px_s=0, max_speed=0, split=False, near=None)),
]


def frames(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.jpg")))
    times_txt = os.path.join(folder, "times.txt")
    if os.path.exists(times_txt):
        with open(times_txt) as f:
            times = [float(line) for line in f]
    else:
        times = [i * 0.5 for i in range(len(files))]
    return list(zip(times, files))


class Replay:
    def __init__(self):
        self.mask = None   # painted-out box pixels of the current frame, full-frame
        self.detector = None
        self._standout, self._changed = finder.standout, finder.changed
        finder.standout, finder.changed = self.standout, self.changed

    def full_frame(self, path):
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
        self.mask = np.zeros(frame.shape[:2], bool)
        self.mask[VIEW_Y:VIEW_Y + h, VIEW_X:VIEW_X + w] = green > 0
        self.view_w, self.view_h = w, h
        return frame

    def standout(self, region):
        out = self._standout(region)
        w = self.detector.water
        out[self.mask[w.y0:w.y1, w.x0:w.x1]] = 0
        return out

    def changed(self, now, before, *args, **kwargs):
        out = self._changed(now, before, *args, **kwargs)
        w = self.detector.water
        out[self.mask[w.y0:w.y1, w.x0:w.x1]] = 0
        return out

    def in_view(self, x, y):
        return VIEW_X <= x < VIEW_X + self.view_w and VIEW_Y <= y < VIEW_Y + self.view_h

    def run(self, folder, model, setting):
        setting = dict(setting)
        bar = setting.pop("kite_p", finder.KITE_P)
        track_p = finder.track_p
        finder.is_kite = lambda t, threshold=bar: track_p(t) is None or track_p(t) >= threshold
        self.detector = det = finder.LiveDetector(WATER, model_path=model, **setting)
        ended, checks, boxed, scored, last = [], 0, 0, 0, None
        for t, path in frames(folder):
            if last is not None and t - last < CHECK_S:
                continue
            last = t
            if det.update(self.full_frame(path), t):
                checks += 1
                scored += sum(1 for tr in det.tracks if tr["misses"] == 0)
                boxed += any(self.in_view(k["x"] + k["w"] / 2, k["y"] + k["h"] / 2) for k in det.kites())
            ended += det.ended
        ended += det.tracks  # still going when the recording stops
        tracks = []
        for tr in ended:
            if tr["hits"] < 2:
                continue
            in_view = sum(self.in_view(p[1] + p[3] / 2, p[2] + p[4] / 2) for p in tr["path"])
            tracks.append({"first": tr["first"], "last": tr["last"], "hits": tr["hits"],
                           "p": finder.track_p(tr), "path": tr["path"], "kite": finder.is_kite(tr),
                           "clip": tr["hits"] >= CLIP_MIN_HITS and finder.is_kite(tr, CLIP_MIN_P)
                           and 2 * in_view >= len(tr["path"])})
        return {"checks": checks, "boxed": boxed, "scored": scored, "tracks": tracks}


def same_kite(a, b, px=25):
    """Do two tracks share a check within px pixels?"""
    at = {p[0]: (p[1] + p[3] / 2, p[2] + p[4] / 2) for p in a["path"]}
    return any(p[0] in at and abs(at[p[0]][0] - p[1] - p[3] / 2) <= px
               and abs(at[p[0]][1] - p[2] - p[4] / 2) <= px for p in b["path"])


def sheet(folder, tracks, out_path):
    """First, middle and last sighting of each track, 3x, the box in red."""
    seq = frames(folder)
    tiles = []
    for i, t in enumerate(tracks):
        for j in sorted({0, len(t["path"]) // 2, len(t["path"]) - 1}):
            p = t["path"][j]
            view = cv2.imread(min(seq, key=lambda s: abs(s[0] - p[0]))[1])
            cx, cy = p[1] + p[3] // 2 - VIEW_X, p[2] + p[4] // 2 - VIEW_Y
            x0 = min(max(cx - 40, 0), view.shape[1] - 80)
            y0 = min(max(cy - 40, 0), view.shape[0] - 80)
            img = cv2.resize(view[y0:y0 + 80, x0:x0 + 80], (240, 240), interpolation=cv2.INTER_NEAREST)
            bx, by = (p[1] - VIEW_X - x0) * 3, (p[2] - VIEW_Y - y0) * 3
            cv2.rectangle(img, (bx - 6, by - 6), (bx + p[3] * 3 + 6, by + p[4] * 3 + 6), (0, 0, 255), 1)
            cv2.rectangle(img, (0, 214), (240, 240), (0, 0, 0), -1)
            text = "#%d t%.0f %dx%d s%.1f" % (i, p[0], p[3], p[4], p[5]) + (" p%.2f" % p[6] if len(p) > 6 else "")
            cv2.putText(img, text, (4, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(img)
    blank = np.zeros_like(tiles[0])
    rows = [np.hstack(tiles[k:k + 6] + [blank] * (6 - len(tiles[k:k + 6]))) for k in range(0, len(tiles), 6)]
    cv2.imwrite(out_path, np.vstack(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    data = os.path.expanduser("~/kitecam-data")
    ap.add_argument("--recordings", default=os.path.join(data, "recordings"))
    ap.add_argument("--model", default=os.path.join(data, "models", "kite.onnx"))
    ap.add_argument("--sheets", help="save a picture of each added or lost kite track in this folder")
    args = ap.parse_args()
    if args.sheets:
        os.makedirs(args.sheets, exist_ok=True)

    replay = Replay()
    for name in sorted(os.listdir(args.recordings)):
        folder = os.path.join(args.recordings, name)
        if not os.path.isdir(folder):
            continue
        print(name)
        base = None
        for label, setting in SETTINGS:
            r = replay.run(folder, args.model, setting)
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
                     sum(t["clip"] for t in r["tracks"]), len(r["tracks"]) - len(kites),
                     r["scored"] / max(r["checks"], 1)))
            if base is None:
                base = kites
                continue
            added = [t for t in kites if not any(same_kite(t, b) for b in base)]
            lost = [b for b in base if not any(same_kite(b, t) for t in kites)]
            for what, ts in (("adds", added), ("loses", lost)):
                for i, t in enumerate(ts):
                    p = t["path"][0]
                    print("      %s #%d: t %.0f-%.0f s, %d hits, P %.2f, from x %d y %d"
                          % (what, i, t["first"], t["last"], t["hits"], t["p"] or 0, p[1], p[2]))
                if ts and args.sheets:
                    sheet(folder, ts, os.path.join(args.sheets, "%s_%s_%s.png" % (
                        name, "".join(c if c.isalnum() else "_" for c in label), what)))


if __name__ == "__main__":
    main()
