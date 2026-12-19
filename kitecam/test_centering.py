"""Run from the repo root with python -m unittest kitecam.test_centering."""
import json
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from webcam import app as camera
import labeler


class CentringTest(unittest.TestCase):
    def test_sample_and_burst_match_search(self):
        old = np.full((300, 300, 3), 50, np.uint8)
        new = old + 100
        with tempfile.TemporaryDirectory() as tmp:
            water = Path(tmp) / "water.json"
            water.write_text('{"polygon":[]}')
            with patch.multiple(camera, SAMPLES_DIR=tmp, WATER_PATH=str(water),
                                last_full_sample=time.time(),
                                latest_spots=(time.time()-1, [(140, 125, .7)], old)), \
                    patch.object(camera.finder, "band", return_value=(10, 20, 260, 270)):
                day, name, _, first = camera.save_sample(new)
                stem = Path(tmp) / day / name
                self.assertEqual(json.loads(stem.with_suffix(".spots.json").read_text()), [[140, 125, .7]])
                np.testing.assert_array_equal(first, old[20:270, 10:260])
                np.testing.assert_array_equal(cv2.imread(str(stem.with_suffix(".jpg"))), first)
                camera.latest_spots = (time.time()-10, [], old)
                day, name, _, first = camera.save_sample(new)
                self.assertFalse((Path(tmp) / day / (name + ".spots.json")).exists())
                np.testing.assert_array_equal(first, new[20:270, 10:260])

    def test_where_saves_exact_click_once(self):
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(
                labeler, DB_PATH=tmp + "/test.db", CROPS_DIR=tmp + "/crops"):
            frame = Path(tmp) / "2026-12-18" / "121212.jpg"
            frame.parent.mkdir()
            cv2.imwrite(str(frame), np.random.default_rng(7).integers(0, 256, (300, 300, 3), dtype=np.uint8))
            image = cv2.imread(str(frame))
            with closing(labeler.connect()) as db:
                db.executescript(labeler.SCHEMA)
                db.execute("INSERT INTO candidates(frame,prev_frame,taken,x,y,w,h,area,score,busy,crop,prev_crop)"
                           " VALUES (?,?,'2026-12-18 12:12:12',148,148,4,4,16,1,0,'a','b')", (str(frame), str(frame)))
                db.commit()
            client = labeler.app.test_client()
            for i, kind in enumerate(("kite", "rider", "wing"), 1):
                data = dict(of=1, x=150+i, y=150, label=kind)
                cid = client.post("/add", json=data).get_json()["id"]
                self.assertEqual(cid, i+1)
                self.assertEqual(client.post("/add", json=data).get_json()["id"], cid)
                row = labeler.candidate(cid)
                np.testing.assert_array_equal(cv2.imread(row["crop"]), image[75:225, 75+i:225+i])
            self.assertIsNone(labeler.candidate(1)["label"])
