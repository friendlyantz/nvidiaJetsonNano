#!/usr/bin/env python
"""Mine not-kite crops from a stretch of the all-day video when nobody was
kiting: every spot the live detector offers that the model gives at least
--min-p is one of its mistakes. Each is cut as the Jetson cuts crops (CUT
px, through JPEG q90 like the minute samples) and saved for train.py.

    mise run mine ~/kitecam-data/video/2026-12-15/100000_band_0_800.h265 \\
        --to 10:30 --out ~/kitecam-data/mined/hard/2026-12-15-dinghies

--model defaults to ~/kitecam-data/models/live.onnx (a copy of the live
model: mine with the model whose mistakes are wanted). Put boats and sails
under mined/hard (train.py gives them their own share of the draws) and
fixed spots on quiet water (masts, buildings, palms) under mined/easy.

Only for stretches known to be kite-free: mining can only ever say "not
kite", so ask whoever watched. Spots near a kite labelled that day are left
out anyway, and repeats (one crop per cell per 5 minutes).

Then check OUT.jpg, a numbered sheet of every crop, highest first in the
picture (sky and far shore) where odd things show up. Move anything that
isn't a boat or a fixed spot (birds, buildings, any shape in open sky: it
may be a far kite) out of mined/ before training, by the names in OUT.txt.
"""
import argparse
import os
import sqlite3
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import finder  # noqa: E402
import replay  # noqa: E402

NEAR_PX, NEAR_S = finder.px(40), 60   # around a labelled kite
CELL_PX, CELL_S = finder.px(12), 300  # one crop per cell per 5 minutes
WARMUP_S = 120                        # a file that starts off the hour follows a camera restart


def labelled_kites(data, day):
    """[(time, x, y)] of the kites labelled on day."""
    db = sqlite3.connect(os.path.join(data, "kitecam.db"))
    return [(time.mktime(time.strptime(t, "%Y-%m-%d %H:%M:%S")), x + w // 2, y + h // 2) for t, x, y, w, h in
            db.execute("SELECT taken, x, y, w, h FROM candidates WHERE substr(taken, 1, 10) = ? AND label = 1", (day,))]


def mine(video, model, out_dir, min_p, avoid):
    det = finder.LiveDetector(replay.WATER, model_path=model, **replay.LIVE)
    offered = []
    track = det._track
    det._track = lambda found, now: (offered.extend(found), track(found, now))
    start = video.times[0] if video.times else 0
    after_restart = video.name[2:6] != "0000"
    seen, kept, near, last = set(), [], 0, None
    for t, frame, _ in video.frames():
        if last is not None and t - last < replay.CHECK_S:
            continue
        last = t
        offered.clear()
        det.update(frame, t)
        if after_restart and t - start < WARMUP_S:
            continue
        for c in offered:
            p = c.get("p") or 0
            if p < min_p:
                continue
            cx, cy = c["x"] + c["w"] // 2, c["y"] + c["h"] // 2
            if any(abs(at - t) <= NEAR_S and np.hypot(ax - cx, ay - cy) <= NEAR_PX for at, ax, ay in avoid):
                near += 1
                continue
            cell = (cx // CELL_PX, cy // CELL_PX, int(t // CELL_S))
            if cell in seen:
                continue
            seen.add(cell)
            crop = cv2.imdecode(cv2.imencode(".jpg", np.ascontiguousarray(finder.crop(frame, cx, cy)),
                                             [cv2.IMWRITE_JPEG_QUALITY, 90])[1], cv2.IMREAD_COLOR)
            name = "%s_%d_%d_%.2f.png" % (time.strftime("%H%M%S", time.localtime(t)), cx, cy, p)
            cv2.imwrite(os.path.join(out_dir, name), crop)
            kept.append(name)
    print("%s: kept %d, left out %d near labelled kites" % (video, len(kept), near), flush=True)
    return kept


def review_sheet(out_dir, names, path, tile=96, cols=15):
    """Numbered tiles, highest in the picture first; OUT.txt maps numbers to files."""
    names = sorted(names, key=lambda n: (int(n.split("_")[2]), n))
    tiles = []
    for i, n in enumerate(names):
        img = cv2.resize(cv2.imread(os.path.join(out_dir, n)), (tile, tile), interpolation=cv2.INTER_AREA)
        cv2.putText(img, str(i), (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        tiles.append(img)
    if not tiles:
        return
    tiles += [np.zeros((tile, tile, 3), np.uint8)] * (-len(tiles) % cols)
    cv2.imwrite(path + ".jpg", np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    with open(path + ".txt", "w") as f:
        f.write("".join("%d %s\n" % (i, n) for i, n in enumerate(names)))
    print("review %s.jpg (numbers in %s.txt)" % (path, path))


def main():
    data = os.path.expanduser("~/kitecam-data")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("videos", nargs="+", help=".h265 hours of the all-day video (mise run video DAY HH)")
    ap.add_argument("--out", required=True, help="new folder, under <data>/mined/hard or <data>/mined/easy")
    ap.add_argument("--model", default=os.path.join(data, "models", "live.onnx"))
    ap.add_argument("--from", dest="start", metavar="HH:MM")
    ap.add_argument("--to", dest="end", metavar="HH:MM")
    ap.add_argument("--min-p", type=float, default=0.3, help="mine what the model gives at least this")
    ap.add_argument("--data", default=data)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    names = []
    for path in args.videos:
        v = replay.Video(path, args.start, args.end)
        day = time.strftime("%Y-%m-%d", time.localtime(v.times[0])) if v.times else ""
        names += mine(v, args.model, args.out, args.min_p, labelled_kites(args.data, day))
    review_sheet(args.out, names, args.out.rstrip("/"))


if __name__ == "__main__":
    main()
