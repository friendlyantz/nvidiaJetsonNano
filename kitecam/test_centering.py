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

    def test_departure_filter_preserves_strong_and_incoming_candidates(self):
        frame = np.full((300, 650, 3), 150, np.uint8)
        before = frame.copy()
        for x in (100, 300):
            before[130:170, x-9:x+9] = 30
        frame[130:170, 491:509] = 30
        spots = [dict(x=x-2, y=148, w=4, h=4) for x in (100, 300, 500)]
        scanner = labeler.Scanner()
        with patch.object(scanner, "load_model"), patch.object(scanner, "model") as model, \
                patch.object(labeler.finder, "find_changed", return_value=spots), \
                patch.object(labeler, "CHANGED_PER_SAMPLE", 2):
            model.p_kite.return_value = [.66, .99, .55]
            kept = scanner.changed_kites(frame, before, [])
        self.assertEqual([c["x"] for c in kept], [298, 498])

    def test_inset_age_and_targeted_review(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(labeler, "DB_PATH", tmp + "/test.db"):
            with closing(labeler.connect()) as db:
                db.executescript(labeler.SCHEMA)
                for prev in ("163335", "163436"):
                    db.execute("INSERT INTO candidates(frame,prev_frame,taken,x,y,w,h,area,score,busy,crop,prev_crop,label)"
                               " VALUES ('a',?,'2026-12-19 16:34:36',148,148,4,4,16,1,0,'a','b',1)",
                               ("2026-12-19/" + prev + ".jpg",))
                db.commit()
            client = labeler.app.test_client()
            page = client.get("/?review=kites&ids=1").get_data(as_text=True)
            self.assertIn("−1 min", page)
            self.assertNotIn('data-id="2"', page)
            self.assertNotIn('class="prev"', client.get("/?review=kites&ids=2").get_data(as_text=True))
            self.assertEqual(client.get("/?review=kites&ids=bad").status_code, 400)
