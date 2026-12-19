#!/usr/bin/env python
"""Train a kite or rider classifier from the labelling page's crops.

Runs on the laptop, usually through the mise tasks (mise.toml at the repo
root: mise run check / train). It reads a copy of the Jetson's labels and
crops, i.e. kitecam.db and candidates/ from /srv/kitecam/data, and writes an
ONNX model that the Jetson's OpenCV 4.1.1 can load with cv2.dnn.

    python train.py                                   # all labels -> ~/kitecam-data/models/kite.onnx
    python train.py --hold 2026-12-14T18:00 2026-12-15T00:00 \
        --compare ~/kitecam-data/models/live.onnx --out /tmp/x.onnx
                                                      # leave a stretch out, then score it and the live model on it
    python train.py --test-day 2026-12-05             # leave a day out, report on it, save nothing

Besides the labels it trains on mined not-kite crops (mine.py): every folder
in <data>/mined/easy/ (quiet water, fixed spots) as ordinary not-kites, and
every folder in <data>/mined/hard/ (sails, boats) as their own HARD_SHARE of
the draws, so a few hundred of them aren't lost among ~75,000 easy
not-kites. Kites get KITE_SHARE. Crops from while the camera was being moved
(MOVING) are left out.

Deploy with `mise run deploy PATH` (see the README's retraining steps); the
live detector picks up the new file by itself.

Neighbouring minutes are near-duplicates, so checks hold out whole stretches
(a day, or --hold), never a random sample.

The model sees the crop centred on a candidate (BGR, as the finder saves
it: CUT px since the narrower lens, 64 before) shrunk to 64x64, minus the
crop's median colour (finder.prep), and gives P(kite).
Riders and wings count as not kite: the public page boxes kites only.
With --target rider, rider labels are positives and other definite labels
are negatives. Mined not-kite crops are omitted since they can contain riders.

The copy of the data defaults to ~/kitecam-data (--data), outside the repo:
the repo is public and the crops show the spot.
"""
import argparse
import glob
import os
import random
import sqlite3
import sys

import cv2
import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from finder import CROP as SIZE, CUT, LIVE_MAX_LONG, LIVE_MIN_AREA, LIVE_MIN_LONG, LIVE_MIN_SCORE, prep  # noqa: E402  (the Jetson preps crops the same way)

NOT_KITE, KITE, UNSURE, RIDER, WING = 0, 1, 2, 3, 4
NOT_RIDER = 5  # training metadata for crops explicitly marked not rider
JETSON_CROPS = "/srv/kitecam/data/candidates"
# Share of the training draws: kites, the hard not-kites (mined/hard), and
# everything else. More hard share cuts false clips on boats but costs far
# kites (15 Dec 2026: at 15%, the dinghy test went from 2 false clips to 1
# and far kites from 20 clips to 10), so it's a dial to test with replays.
KITE_SHARE, HARD_SHARE = 0.5, 0.15
# The camera was being moved or refocused: frames in these stretches aren't
# the view the labels describe.
MOVING = [("2026-12-11 19:15:00", "2026-12-12 07:03:30"),   # new lens out of focus
          ("2026-12-13 11:58:30", "2026-12-13 12:05:30"),
          ("2026-12-13 12:41:00", "2026-12-13 13:32:00"),   # narrower lens fitted, not yet levelled
          ("2026-12-13 14:46:00", "2026-12-13 14:48:00")]   # re-aimed


def is_strong(score, area, w, h):
    """Would the live rule pass it to the model? (finder.LiveDetector's defaults)"""
    return score >= LIVE_MIN_SCORE and area >= LIVE_MIN_AREA and LIVE_MIN_LONG <= max(w, h) <= LIVE_MAX_LONG


def load(data_dir, positive=KITE):
    with sqlite3.connect(os.path.join(data_dir, "kitecam.db")) as conn:
        columns = {r[1] for r in conn.execute("PRAGMA table_info(candidates)")}
        where = "label IS NOT NULL AND label != ?"
        if positive == RIDER and "not_rider_at" in columns:
            where += " OR (label IS NULL AND not_rider_at IS NOT NULL)"
        rows = conn.execute("SELECT taken, crop, label, score, area, w, h FROM candidates WHERE " + where,
                            (UNSURE,)).fetchall()
    images, meta = [], []
    for taken, crop, label, score, area, w, h in rows:
        if any(a <= taken < b for a, b in MOVING):
            continue
        path = os.path.join(data_dir, "candidates", os.path.relpath(crop, JETSON_CROPS))
        img = cv2.imread(path)
        if img is None or img.shape[:2] not in ((SIZE, SIZE), (CUT, CUT)):
            continue
        if img.shape[0] != SIZE:  # shrunk here as prep() would, so all stack together
            img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        images.append(img)
        meta.append({"day": taken[:10], "taken": taken, "label": NOT_RIDER if label is None else label,
                     "positive": int(label == positive),
                     "strong": is_strong(score, area, w, h)})
    if not images:
        raise ValueError("No readable labelled crops in %s" % data_dir)
    return np.stack(images), meta


def mined(folders):
    """The crops in mine.py's output folders, shrunk to SIZE like the labels."""
    out = []
    for folder in folders:
        for f in sorted(glob.glob(os.path.join(folder, "*.png"))):
            img = cv2.imread(f)
            if img is None or img.shape[:2] not in ((SIZE, SIZE), (CUT, CUT)):
                continue
            out.append(img if img.shape[0] == SIZE else cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA))
    return out


def subfolders(path):
    return sorted(d for d in glob.glob(os.path.join(path, "*")) if os.path.isdir(d))


class Net(nn.Module):
    """Four conv blocks and two dense layers, ~125k weights. Only ops that
    OpenCV 4.1.1's ONNX importer knows (see export)."""

    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(i, o, 3, padding=1)
                                    for i, o in ((3, 16), (16, 32), (32, 64), (64, 64))])
        self.f1 = nn.Linear(64 * 4 * 4, 64)
        self.f2 = nn.Linear(64, 2)
        self.drop = nn.Dropout(0.3)

    def forward(self, x):
        for c in self.convs:
            x = F.max_pool2d(F.relu(c(x)), 2)
        x = self.drop(F.relu(self.f1(x.flatten(1))))
        return self.f2(x)


def to_tensor(images):
    return torch.from_numpy(prep(images))


def augment(x):
    """Small shifts, mirror, contrast and white-balance changes, sensor noise.
    x is already prepped (water at about 0)."""
    n = x.shape[0]
    x = F.pad(x, (3, 3, 3, 3), mode="reflect")
    dx, dy = random.randint(0, 6), random.randint(0, 6)
    x = x[:, :, dy:dy + SIZE, dx:dx + SIZE]
    flip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    gain = 0.7 + 0.6 * torch.rand(n, 1, 1, 1, device=x.device)
    balance = 0.85 + 0.3 * torch.rand(n, 3, 1, 1, device=x.device)
    return x * gain * balance + 0.04 * torch.randn_like(x)


def train(images, labels, epochs, device, hard=None, kite_share=KITE_SHARE, hard_share=HARD_SHARE, seed=0,
          draws_per_epoch=None):
    """hard: per image, True for a hard negative (drawn as hard_share)."""
    random.seed(seed)
    torch.manual_seed(seed)
    model = Net().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    # Kept as float16, prepped in chunks: ~80,000 crops as float32 (~3.8 GB)
    # got the run killed on a laptop short of swap. Batches go back to float32.
    x_all = torch.cat([to_tensor(images[i:i + 8192]).half() for i in range(0, len(images), 8192)]).to(device)
    y_all = torch.tensor(labels, device=device)
    k = np.array(labels) == 1
    h = np.zeros(len(labels), bool) if hard is None else (np.array(hard) & ~k)
    if not h.any():
        hard_share = 0.0
    rest = ~k & ~h
    w = np.where(k, kite_share / max(k.sum(), 1),
                 np.where(h, hard_share / max(h.sum(), 1), (1 - kite_share - hard_share) / max(rest.sum(), 1)))
    print("draws: positives %.0f%% (%d crops), hard negatives %.0f%% (%d), other negatives %.0f%% (%d)"
          % (100 * kite_share, k.sum(), 100 * hard_share, h.sum(), 100 * (1 - kite_share - hard_share), rest.sum()),
          flush=True)
    sampler = torch.utils.data.WeightedRandomSampler(w, num_samples=draws_per_epoch or len(labels), replacement=True)
    batches = 128
    for epoch in range(epochs):
        model.train()
        idx = torch.tensor(list(sampler))
        total = 0.0
        for b in range(0, len(idx), batches):
            j = idx[b:b + batches].to(device)
            loss = F.cross_entropy(model(augment(x_all[j].float())), y_all[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(j)
        if epoch % 10 == 9 or epoch == epochs - 1:
            print("epoch %d  loss %.3f" % (epoch + 1, total / len(idx)), flush=True)
    model.eval()
    return model


@torch.no_grad()
def predict(model, images, device):
    out = []
    for b in range(0, len(images), 512):
        out.append(F.softmax(model(to_tensor(images[b:b + 512]).to(device)), 1)[:, 1].cpu())
    return torch.cat(out).numpy()


def report(p, meta):
    """Positive predictions by label at several thresholds, for all crops
    and for the subset the live rule would box (strong)."""
    groups = {}
    for m, prob in zip(meta, p):
        name = {KITE: "kite", RIDER: "rider", WING: "wing", NOT_RIDER: "not rider"}.get(m["label"], "not kite")
        for scope in ("all", "strong"):
            if scope == "all" or m["strong"]:
                groups.setdefault((scope, name), []).append(prob)
    ths = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)
    print("\n%-7s %-9s %6s   %s" % ("", "", "n", "  ".join("p>=%-4g" % t for t in ths)))
    for (scope, name), v in sorted(groups.items()):
        v = np.array(v)
        print("%-7s %-9s %6d   %s" % (scope, name, len(v),
                                     "  ".join("%5.1f%%" % (100 * (v >= t).mean()) for t in ths)))


def export(model, path):
    """Write the ONNX graph by hand with opset 9 ops (Conv, Relu, MaxPool,
    Flatten, Gemm, Softmax) and an old IR version, so OpenCV 4.1.1 reads it."""
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    nodes, inits, x = [], [], "input"
    for i in range(len(model.convs)):
        w, b = "conv%d.w" % i, "conv%d.b" % i
        inits += [numpy_helper.from_array(sd["convs.%d.weight" % i], w),
                  numpy_helper.from_array(sd["convs.%d.bias" % i], b)]
        nodes += [helper.make_node("Conv", [x, w, b], ["c%d" % i], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
                  helper.make_node("Relu", ["c%d" % i], ["r%d" % i]),
                  helper.make_node("MaxPool", ["r%d" % i], ["p%d" % i], kernel_shape=[2, 2], strides=[2, 2])]
        x = "p%d" % i
    nodes.append(helper.make_node("Flatten", [x], ["flat"], axis=1))
    for name, src, dst in (("f1", "flat", "g1"), ("f2", "a1", "logits")):
        inits += [numpy_helper.from_array(sd[name + ".weight"], name + ".w"),
                  numpy_helper.from_array(sd[name + ".bias"], name + ".b")]
        nodes.append(helper.make_node("Gemm", [src, name + ".w", name + ".b"], [dst], transB=1))
        if name == "f1":
            nodes.append(helper.make_node("Relu", ["g1"], ["a1"]))
    nodes.append(helper.make_node("Softmax", ["logits"], ["prob"], axis=1))
    graph = helper.make_graph(
        nodes, "kite", [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, SIZE, SIZE])],
        [helper.make_tensor_value_info("prob", TensorProto.FLOAT, [1, 2])], inits)
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 9)], producer_name="kitecam")
    m.ir_version = 4
    onnx.checker.check_model(m)
    onnx.save(m, path)


def check_export(path, model, images, device):
    """The positive score through cv2.dnn must match PyTorch."""
    net = cv2.dnn.readNetFromONNX(path)
    net.setInput(prep(images))
    diff = np.abs(net.forward()[:, 1] - predict(model, images, device)).max()
    print("cv2.dnn vs torch, max difference: %.2g" % diff)
    assert diff < 1e-3


def onnx_p(path, images):
    """Positive scores from a model file, as the Jetson runs it (cv2.dnn)."""
    net = cv2.dnn.readNetFromONNX(path)
    out = []
    for b in range(0, len(images), 256):
        net.setInput(prep(images[b:b + 256]))
        out.append(net.forward()[:, 1])
    return np.concatenate(out) if out else np.zeros(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=os.path.expanduser("~/kitecam-data"))
    ap.add_argument("--target", choices=("kite", "rider"), default="kite")
    ap.add_argument("--test-day", help="hold out this day (YYYY-MM-DD) and report on it")
    ap.add_argument("--hold", nargs=2, action="append", default=[], metavar=("FROM", "TO"),
                    help="leave labels taken in this stretch out of training and report on them"
                         " (YYYY-MM-DDTHH:MM); repeatable")
    ap.add_argument("--compare", action="append", default=[], metavar="MODEL.onnx",
                    help="also score this model (e.g. the live one) on the held-out labels")
    ap.add_argument("--out", help="write the model here (default without --test-day or --hold:"
                    " <data>/models/<target>.onnx)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--kite-share", type=float, default=KITE_SHARE)
    ap.add_argument("--hard-share", type=float, default=HARD_SHARE)
    ap.add_argument("--not-kite", action="append", default=[], metavar="DIR",
                    help="more mined not-kite folders (default: every folder in <data>/mined/easy)")
    ap.add_argument("--hard", action="append", default=[], metavar="DIR",
                    help="more hard not-kite folders (default: every folder in <data>/mined/hard)")
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if args.target == "rider" and (args.not_kite or args.hard):
        ap.error("mined not-kite crops are only supported for --target kite")
    images, meta = load(args.data, KITE if args.target == "kite" else RIDER)
    days = sorted({m["day"] for m in meta})
    for d in days:
        ms = [m for m in meta if m["day"] == d]
        print("%s: %d crops, %d labelled %s" % (d, len(ms), sum(m["positive"] for m in ms), args.target))
    # "2026-12-15T10:30" works as well as "2026-12-15 10:30" (mise passes no quotes).
    holds = [tuple(x.replace("T", " ") for x in h) for h in args.hold]

    def held(m):
        return m["day"] == args.test_day or any(a <= m["taken"] < b for a, b in holds)
    test = [i for i, m in enumerate(meta) if held(m)]
    fit = [i for i, m in enumerate(meta) if not held(m)]
    easy, hard = [], []
    if args.target == "kite":
        easy_dirs = subfolders(os.path.join(args.data, "mined", "easy")) + args.not_kite
        hard_dirs = subfolders(os.path.join(args.data, "mined", "hard")) + args.hard
        easy, hard = mined(easy_dirs), mined(hard_dirs)
        print("mined not-kites: %d from %d easy folders, %d from %d hard folders"
              % (len(easy), len(easy_dirs), len(hard), len(hard_dirs)), flush=True)
    labels = [meta[i]["positive"] for i in fit] + [0] * (len(easy) + len(hard))
    if set(labels) != {0, 1}:
        ap.error("training after holdouts needs both positive and negative crops")
    parts = [images[fit]] + ([np.stack(easy)] if easy else []) + ([np.stack(hard)] if hard else [])
    fit_images = np.concatenate(parts) if len(parts) > 1 else parts[0]
    is_hard = [False] * (len(fit) + len(easy)) + [True] * len(hard)
    del parts, easy, hard
    # The rider labels are sparse. Draw new negatives each epoch without
    # repeating each rider dozens of times per epoch.
    rider_draws = min(len(labels), 8 * sum(labels)) if args.target == "rider" else None
    model = train(fit_images, labels, args.epochs, device, is_hard, args.kite_share, args.hard_share,
                  draws_per_epoch=rider_draws)
    if test:
        held_images, held_meta = images[test], [meta[i] for i in test]
        print("\nHeld out (%s): share of each group called %s, this model" % (args.test_day or holds, args.target))
        report(predict(model, held_images, device), held_meta)
        for path in args.compare:
            print("\n... and %s on the same labels" % os.path.basename(path))
            report(onnx_p(path, held_images), held_meta)
    out = args.out or (None if args.test_day or holds else os.path.join(args.data, "models", args.target + ".onnx"))
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        export(model, out)
        check_export(out, model, fit_images[:64], device)
        print("wrote", out)


if __name__ == "__main__":
    main()
