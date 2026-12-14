#!/usr/bin/env python
"""Train the kite crop classifier from the labelling page's crops.

Runs on the laptop, usually through the mise tasks (mise.toml at the repo
root: mise run check / train). It reads a copy of the Jetson's labels and
crops, i.e. kitecam.db and candidates/ from /srv/kitecam/data, and writes an
ONNX model that the Jetson's OpenCV 4.1.1 can load with cv2.dnn.

    python train.py --test-day 2026-12-05   # check on a held-out day, saves nothing
    python train.py                         # final model, all days -> ~/kitecam-data/models/kite.onnx

Then copy the model to the Jetson's /srv/kitecam/models/kite.onnx; the live
detector picks up the new file by itself.

Neighbouring minutes are near-duplicates, so the check holds out whole days,
never a random sample.

The model sees the crop centred on a candidate (BGR, as the finder saves
it: CUT px since the narrower lens, 64 before) shrunk to 64x64, minus the
crop's median colour (finder.prep), and gives P(kite).
Riders and wings count as not kite: the public page boxes kites only.

The copy of the data defaults to ~/kitecam-data (--data), outside the repo:
the repo is public and the crops show the spot.
"""
import argparse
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
JETSON_CROPS = "/srv/kitecam/data/candidates"


def is_strong(score, area, w, h):
    """Would the live rule pass it to the model? (finder.LiveDetector's defaults)"""
    return score >= LIVE_MIN_SCORE and area >= LIVE_MIN_AREA and LIVE_MIN_LONG <= max(w, h) <= LIVE_MAX_LONG


def load(data_dir):
    conn = sqlite3.connect(os.path.join(data_dir, "kitecam.db"))
    rows = conn.execute(
        "SELECT taken, crop, label, score, area, w, h FROM candidates"
        " WHERE label IS NOT NULL AND label != ?", (UNSURE,)).fetchall()
    images, meta = [], []
    for taken, crop, label, score, area, w, h in rows:
        path = os.path.join(data_dir, "candidates", os.path.relpath(crop, JETSON_CROPS))
        img = cv2.imread(path)
        if img is None or img.shape[:2] not in ((SIZE, SIZE), (CUT, CUT)):
            continue
        if img.shape[0] != SIZE:  # shrunk here as prep() would, so all stack together
            img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        images.append(img)
        meta.append({"day": taken[:10], "label": label, "kite": int(label == KITE),
                     "strong": is_strong(score, area, w, h)})
    return np.stack(images), meta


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


def train(images, kite, epochs, device, seed=0):
    random.seed(seed)
    torch.manual_seed(seed)
    model = Net().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    x_all = to_tensor(images).to(device)
    y_all = torch.tensor(kite, device=device)
    # Kites are ~6% of the crops: draw them about a third of the time.
    w = np.where(np.array(kite) == 1, 0.33 / max(sum(kite), 1), 0.67 / max(len(kite) - sum(kite), 1))
    sampler = torch.utils.data.WeightedRandomSampler(w, num_samples=len(kite), replacement=True)
    batches = 128
    for epoch in range(epochs):
        model.train()
        idx = torch.tensor(list(sampler))
        total = 0.0
        for b in range(0, len(idx), batches):
            j = idx[b:b + batches].to(device)
            loss = F.cross_entropy(model(augment(x_all[j])), y_all[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(j)
        if epoch % 10 == 9 or epoch == epochs - 1:
            print("epoch %d  loss %.3f" % (epoch + 1, total / len(idx)))
    model.eval()
    return model


@torch.no_grad()
def predict(model, images, device):
    out = []
    for b in range(0, len(images), 512):
        out.append(F.softmax(model(to_tensor(images[b:b + 512]).to(device)), 1)[:, 1].cpu())
    return torch.cat(out).numpy()


def report(p, meta):
    """Kites kept and false boxes at a few thresholds, for everything and
    for what the live rule would box (strong)."""
    groups = {}
    for m, prob in zip(meta, p):
        name = {KITE: "kite", RIDER: "rider", WING: "wing"}.get(m["label"], "not kite")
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
    """The ONNX file through cv2.dnn must give the same P(kite) as PyTorch."""
    net = cv2.dnn.readNetFromONNX(path)
    net.setInput(prep(images))
    diff = np.abs(net.forward()[:, 1] - predict(model, images, device)).max()
    print("cv2.dnn vs torch, max difference: %.2g" % diff)
    assert diff < 1e-3


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=os.path.expanduser("~/kitecam-data"))
    ap.add_argument("--test-day", help="hold out this day (YYYY-MM-DD) and report on it")
    ap.add_argument("--out", help="write the model here (default without --test-day:"
                    " <data>/models/kite.onnx)")
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    images, meta = load(args.data)
    days = sorted({m["day"] for m in meta})
    for d in days:
        ms = [m for m in meta if m["day"] == d]
        print("%s: %d crops, %d kites" % (d, len(ms), sum(m["kite"] for m in ms)))

    test = [i for i, m in enumerate(meta) if m["day"] == args.test_day]
    fit = [i for i, m in enumerate(meta) if m["day"] != args.test_day]
    model = train(images[fit], [meta[i]["kite"] for i in fit], args.epochs, device)
    if test:
        print("\nHeld-out day %s (share of each group the model calls kite):" % args.test_day)
        report(predict(model, images[test], device), [meta[i] for i in test])
    out = args.out or (None if args.test_day else os.path.join(args.data, "models", "kite.onnx"))
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        export(model, out)
        check_export(out, model, images[:64], device)
        print("wrote", out)


if __name__ == "__main__":
    main()
