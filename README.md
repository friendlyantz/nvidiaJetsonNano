# Kite cam on a Jetson Nano

A public weather cam for a kite spot, running on a Jetson Nano behind a window. The page shows the live view with boxes around kites, how many kites were out yesterday and today, and clips of recent kiters. It sends a push notification when people are kiting and reports the kite count to [Bora](https://bora.au), a wind map.

Kites are small in the picture (about 15–20 px since the 13 Dec 2026 lens), so stock detectors (COCO/YOLO "kite") don't work. A small GPU search model suggests spots and a CNN trained on hand labels decides which are kites. CPU rules take over if the GPU search is unavailable.

> **This repo is public.** Never commit the spot's location, station names or IDs, LAN addresses or secrets. They live in `/srv/kitecam/config.json` on the Jetson ([Configuration](#configuration)).

The laptop's git repo is the source of truth. The Jetson has a checkout and only gets code by fast-forwarding to what was pushed ([Deploy](#deploy)). How the project got here: [docs/how-it-got-here.md](docs/how-it-got-here.md).

## Layout

| Path | What |
|---|---|
| `webcam/app.py` | camera server: public view and page, live detection, clips, track log, samples, all-day video |
| `webcam/templates/`, `webcam/static/` | `live.html` (public page), `preview.html` (LAN), app manifest, service worker, icons |
| `kitecam/finder.py` | rules finder, live detector and tracker, kite CNN wrapper, lens scale (`VIEW_SCALE`, `px()`) |
| `kitecam/search.py` | the search net on the GPU (TensorRT) |
| `kitecam/labeler.py` | labelling service: labelling page, Tracks page, wind poller; runs `notify.py`, `bora.py`, `camwatch.py` |
| `kitecam/notify.py`, `bora.py`, `camwatch.py` | ntfy kite alerts, Bora push, private "camera stopped" alert |
| `kitecam/sun.py`, `kitecam/water.json` | daylight times; search area, zones and areas in pixels |
| `kitecam/train/` | `train.py` (CNN), `replay.py` (detector replays), `jetson.sh` (sync, deploy, video) |
| `mise.toml` | laptop tasks ([Models](#models)) |
| `basics/`, `matPLotLib/`, `openCV/`, `webcam/app_*.py` | early experiments, unused |

## Platform

| Item | Fact |
|---|---|
| Board | Jetson Nano B01 4 GB, JetPack 4.4.1 (CUDA 10.2, TensorRT 7.1.3), Ubuntu 18.04, Python 3.6.9, OpenCV 4.1.1 with GStreamer, Flask 2.0.3 |
| Camera | IMX219 on CAM0, full sensor 3264×2464 at ~2 fps via `nvarguscamerasrc`, `EXPOSURE_EV` 0 (−1 until 15 Dec 2026). Narrower M12 lens since 13 Dec 2026, fitted turned 16.9° (`ROTATE_DEG`, every frame is levelled) |
| Storage | 200 GB SD card (2018). Video ~20 GB a day, self-limited; crops and samples ~0.5–0.9 GB a day, samples and unlabelled crops deleted after 30 days |
| Power | 5–10 W |
| Access | SSH, key only; passwordless sudo. Login shell is zsh: keep one-liners POSIX, add `< /dev/null` to remote commands that could read stdin |

Gotchas:
- A killed camera process leaves `nvargus-daemon` stuck. Always restart the camera server as: `sudo systemctl stop onlycams-server && sudo systemctl restart nvargus-daemon && sudo systemctl start onlycams-server`, then check the log shows `recording …`.
- Memory is tight (~800 MB free with the search net running). Test scripts on the Jetson should copy crops and stay small.
- Pink cast at the edges (ISP tuned for the stock lens). Auto-exposure takes ~1 minute to settle.

## Services

| Service | Code | Port | Reachable from | Does |
|---|---|---|---|---|
| `onlycams-server` | `webcam/app.py` | 5000 | internet via Cloudflare tunnel (allowlisted paths), LAN | owns the camera; everything live |
| `kitecam-labeler` | `kitecam/labeler.py` | 5001 | LAN only | labelling queue and pages, wind, ntfy, Bora, camera watch; safe to restart any time |
| `cloudflared` | Cloudflare apt package | – | outbound only | tunnels the public hostname to `localhost:5000` |

The camera sleeps from dusk to first light (sun 6° below the horizon); the page then shows the last daylight picture, dimmed.

## Public page

`/` and `/live`: the live view (refreshed every 3 s, kites boxed with the model's confidence; on phones 2.2× larger and scrollable), **Kites out** (most kites at once per 10 min, yesterday and today, in front of the station wind and the rest of today's forecast), **Recent kiters** (newest 3 clips), **What it costs to run**, and wind links from the config. Installs as an app; the service worker only shows "The camera can't be reached" when the page can't load.

Only these paths answer through the tunnel (`PUBLIC_PATHS` / `PUBLIC_CLIP` in `app.py`); anything else, including new routes, is a 404 from outside:

| Path | Cache |
|---|---|
| `/`, `/live` | `max-age=30`, cached at Cloudflare by a Cache Rule |
| `/latest.jpg?t=<3 s slot>` | `max-age=3`: every viewer asks for the same slot |
| `/kites/recent.js?t=<30 s slot>` | `max-age=30` (JSON named `.js` so Cloudflare caches it) |
| `/kites/<day>/<HHMMSS_x>.gif` | a week, immutable |
| manifest, `/sw.js`, icons | `no-cache` / a day |

Made-up `?t=` values redirect to the current slot. Upload stays ~0.3 Mbit/s whatever the viewer count. Cloudflare's free plan forbids video, hence JPEG snapshots and small GIFs.

## LAN-only tools

| URL | What |
|---|---|
| `:5000/preview` | the view with every candidate boxed and scored, search area, zones |
| `:5000/stream`, `:5000/tracks.json` | full-rate MJPEG; latest 50 tracks |
| `:5001/` | **Kites** shows scores closest to 50% first. Cards at 50% or above start as Kite. Lower and unscored cards start as Noise. Tap to correct a label, then choose Save page. The queue shows scores from 2% to under 98% plus 1 in 20 of the rest. **Show all** lists every unlabelled crop. **Sure kites** lists the 98%+ crops. |
| `:5001/?view=riders` | **Riders** shows pending crops with rider scores closest to 50% first. Tap to mark a rider or unsure. **Save page** marks the remaining crops as **Not rider**, leaving them available on Kites. Use **where** or **Add a rider** to save a crop centred on a missed person. |
| `:5001/?review=kites` | **Review labels** shows the lowest-scoring confirmed kites and riders first. **Possible missed kites** and **Possible missed riders** show the highest-scoring crops with earlier negative labels. Tap to correct a label, then choose **Save changes**. |
| `:5001/add` | click in a kite the finder missed |
| `:5001/tracks` | day map of tracks, kites per zone, wind |

Each label describes the object at the crop’s centre. **Noise** is the background label formerly called **Not kite**. Use it for wakes, boats, and other objects outside the kite, rider and wing labels. Noise removes the crop from both queues. **Not rider** records a decision for Riders and leaves the crop available on Kites. **Unsure** keeps the crop out of both training sets.

## How detection works

```
camera frame (levelled)
   └─► search net (GPU): up to 10 spots across the band
       CPU rules if the search net is unavailable       │
                                                        ▼
                    kite CNN scores a crop of each spot (CPU)
                                                        ▼
            tracker: seen over 3+ s, P ≥ 0.9, moved ≥ px(10)
                                                        ▼
                 box on the public view, clip, alerts, Bora
```

- **Checks** run back to back while the sun is above −2°, with a 0.5 s floor (`LIVE_CHECK_S`). The tracker counts elapsed seconds.
- **Rules finder** (`finder.py`): colour or darkness standing out from a local median inside the water area, with sizes scaled by `px()`. It supplies live candidates if GPU search is unavailable. Set `LIVE_SEARCH_ONLY = False` in `webcam/app.py` to combine both finders again.
- **Search net** (`search.py`, `/srv/kitecam/models/search.trt`): the live proposal finder. It was trained on the old lens, so the band is shrunk by `VIEW_SCALE` to match. The CNN and tracker still judge its proposals. Set `LIVE_SEARCH = False` in `webcam/app.py` to use the CPU finder.
- **Kite CNN** (`/srv/kitecam/models/kite.onnx`, `cv2.dnn`): sees a 150 px cut shrunk to 64×64. A new file is picked up live, no restart. The shrinking happens only in the model's input (`finder.prep`). Crops are saved at the camera's full resolution (150×150 px, 64 px before 13 Dec 2026), and labelled ones are never deleted, so a retrain can use a tighter or sharper view of the same labels without relabelling.
- **One kite, one box**: a near kite is 40–80 px across and often comes through as 2–4 pieces (tips, a stretch of canopy), each a kite to the CNN. Kite pieces within ~35 px of each other, whose combined box stays kite-sized (≤ ~94 px), become one candidate (`finder.merge_pieces`), so a kite is boxed, tracked, counted and clipped once.
- **Clips** (`data/clips/`): ≥ 4 hits over ≥ 3 s, P ≥ 0.9 (`CLIP_MIN_P`; 0.7 until sails got through on 15 Dec 2026), moved, inside the public view; one per kite per 3 min. Kept 7 days, at most 1,000.
- **Tracks** (`data/tracks.db`): every track seen twice with its path and P; tracks under P 0.2 aren't logged.
- **Learning mode** (`"learning": true` in config.json, for days after a camera change): detection and labelling go on, nothing goes public.
- **Samples** (`samples/`): a band of the water once a minute (+ a full frame hourly). The labeller runs the rules on each, adds up to 10 likely kites from the live finder and 4 search-net spots, and saves crops to `data/candidates/`, labels in `data/kitecam.db` (0 noise, 1 kite, 2 unsure, 3 rider, 4 wing). The label describes the object at the centre. If both a kite and rider are visible, save a crop centred on each.
- **Crop centring**. Band samples use the frame the GPU searched when recent spots are available. Select **Show saved crops without movement** to judge the training still. **Where → Save centred** uses the exact click. The inset shows the earlier frame and its age. For frame-change proposals below 90% kite probability, the labeller skips spots where strong central contrast has disappeared.
- **Rider CNN** (`/srv/kitecam/models/rider.onnx`, optional): uses the same crop format and ranks the LAN rider queue by its own score. Rider training uses rider labels as positives and other definite labels, including Not rider, as negatives. **Review labels → Possible missed riders** ranks crops marked Not rider or Noise. After installing the labeler changes, copy the rider ONNX file into place with a temporary filename and rename it to `rider.onnx`. The labeler loads it on a scan and scores unlabelled crops first.
- **All-day video** (`video/`): every daylight frame of the band, hardware H.265 at QP 15, one file an hour plus a `.txt` of frame times. Oldest days go to stay under 80 GB with 30 GB free. `"video": false` in config.json stops it (no restart). For replaying days through the detector.
- **Alerts**: one ntfy "Kiters on the water" per session (2 kite tracks within 15 min, P ≥ 0.9, `notify.MIN_P`), "Getting busy" on +2 kites, max one per 15 min. Bora gets the kite count once a minute. `camwatch.py` sends a private alert if no sample is saved for 10 min in daylight.
- **Wind** (`data/wind.db`): station observations every 10 min, and an hourly Open-Meteo forecast for a point on the water, both polled by the labeller; drawn behind the Kites out bars (`wind_bins()`, `forecast_bins()` in `app.py`). The forecast is scaled to match the station's last 3 hours, since the model reads lighter than the shore.

## Models

Trained on the laptop (Apple M1). One training at a time and at most two replays, or the laptop runs out of memory. The data lives outside the repo, which is public, because the crops show the spot:

| `~/kitecam-data/` | What |
|---|---|
| `kitecam.db`, `candidates/` | labels and crops, copied from the Jetson by `mise run sync` |
| `mined/easy/<name>/` | mined not-kites from quiet water (fixed spots: masts, buildings, palms) |
| `mined/hard/<name>/` | mined boats and sails, drawn as their own 15% of training (`train.py` `HARD_SHARE`) |
| `mined-aside/` | crops taken out of `mined/` on review (birds, sky, maybe-kites); never trained on |
| `models/live.onnx` | a copy of the live model (`mise run live`) |
| `video/<day>/` | hours of the all-day video (`mise run video`) |

| Task (from anywhere in the repo) | Does |
|---|---|
| `mise run sync` | labels, crops and DBs from the Jetson |
| `mise run live` | copies the live model to `models/live.onnx` |
| `mise run video DAY [HH]` | copies a day or an hour of video (~2.3 GB an hour) |
| `mise run mine VIDEO --out DIR [--from --to]` | mines a kite-free stretch as not-kite crops, with a review sheet |
| `mise run train [--hold FROM TO --compare MODEL --out PATH]` | trains on every label plus `mined/`; with `--hold`, leaves a stretch out and scores it |
| `mise run train --target rider [--test-day YYYY-MM-DD]` | trains the rider CNN on hand-labelled crops; writes `~/kitecam-data/models/rider.onnx` for a full run |
| `mise run replay VIDEO --model A --model B --clips [--sheets DIR]` | replays video through the live detector, listing each model's public clips |
| `mise run deploy [MODEL]` / `rollback` | makes a model live (keeps `kite.prev.onnx`) / goes back |
| `mise run retrain` | sync + train; never deploys |

The Jetson's address goes in an untracked `mise.local.toml` (`KITECAM_HOST`).

**Live now** is CNN `7bc2268d` (17 Dec 2026). It used all synced labels (4,164 kite crops) and the existing mined negatives. Hard negatives made up 20% of training draws and included 89 hand-labelled false positives. Search net v3 uses old-lens data.

### Retraining, step by step

Retrain after a day with a new kind of mistake (boats boxed, kites missed) or a few hundred new labels. Only the last step touches the live system.

1. Open **Kites** on port 5001, correct the preselected labels, then choose **Save page**. On boat days, use **Sure kites** to check for sails the model scored at 98% or higher.
2. **Copy** the labels and the live model: `mise run sync`, `mise run live`.
3. **Mine the mistakes**, if the live model boxed boats or other things. This needs a stretch when nobody was kiting, confirmed by someone who watched (mining can only say "not kite", so never guess). Copy it (`mise run video 2026-12-15 10`), then mine the first half and keep the second half for testing:

   `mise run mine ~/kitecam-data/video/2026-12-15/100000_band_0_800.h265 --to 10:30 --out ~/kitecam-data/mined/hard/2026-12-15-dinghies`

   Open the sheet it writes beside the folder (`2026-12-15-dinghies.jpg`, numbers in `.txt`). Move anything that isn't a boat or a fixed spot (birds, buildings, any shape in open sky: a far kite looks like that) to `~/kitecam-data/mined-aside/`.
4. **Train a test model** that leaves out the newest labels, and score it next to the live model on them:

   `mise run train --hold 2026-12-15T10:30 2026-12-16T00:00 --compare ~/kitecam-data/models/live.onnx --out ~/kitecam-data/models/test.onnx`

   In the tables, kites called kite at P ≥ 0.9 shouldn't drop and not-kites passed shouldn't rise.
5. **Replay** the test model against the live one on video it wasn't trained on: the held-out half of the boat stretch, a kite session and quiet water.

   `mise run replay ~/kitecam-data/video/2026-12-15/100000_band_0_800.h265 --from 10:30 --model ~/kitecam-data/models/live.onnx --model ~/kitecam-data/models/test.onnx --clips --sheets ~/kitecam-data/sheets`
6. **Look** at the pictures in `--sheets` for every clip that differs. A count can't tell a sail from a kite.
7. **Train the final model** on everything: `mise run train` (writes `~/kitecam-data/models/kite.onnx`).
8. **Deploy, with the maintainer's OK**: `mise run deploy`. The detector and the labelling queue pick it up within a minute; `mise run rollback` undoes it. Update **Live now** above.

Deploy only if it's no worse on boats and not clearly worse on kites. Video from before 13 Dec 2026 and the `/stream` recordings show the old lens: their numbers no longer mean anything.

Lessons so far:
- More kite labels made r8 box green spinnakers. Mining that model's own high scores on a kite-free race hour (r9) fixed it without losing kites; a sailing school's dinghies the next day needed the same (r10).
- Giving mined sails their own share of training (r10b) cut false clips most, but costs far kites: a dial to test, not a free win.
- Mine only what's on the water. A shape in open sky may be a kite: ask before calling it not-kite.
- Labels on new days, light and boat traffic teach far more than more of the same.
- A tighter view (the middle 96 px of each crop, kites 1.5× bigger to the model) did worse than the 150 px view when tested on 15 Dec 2026's labels: fewer kites and more false passes, with or without the old-lens labels. New-lens labels alone (two sessions) caught ~60% of that day's kites at P ≥ 0.9; with the old-lens labels, 77%. Try again once new-lens labels cover several different days.

## Configuration

`kitecam/water.json` (in git, pixels only; both services reload it): `polygon` (search area: the water plus a strip of sky above the far shore), `valid_from` (last camera move), `zones` (pier / middle / shore by x), `areas` (west beach, kiddie pool). After moving the camera: redraw the area, set `valid_from`, redo `CROP_H`/`CROP_W`/`PRIVATE`/`ROTATE_DEG` in `app.py` and `VIEW_SCALE` in `finder.py`, and turn on learning mode until the models are retrained.

`/srv/kitecam/config.json` (Jetson only, never in git; read every 30 s or on use):

| Key | What |
|---|---|
| `wind` | observations feed URL, station id, name |
| `location` | lat/lon for daylight times |
| `links` | public footer links |
| `ntfy` | `topic`, `url`, optional `server`; `alert_topic` for the private camera alert |
| `bora` | `token`, `spot`, optional `url` |
| `forecast` | `lat`, `lon` of a point on the water (0.1°), for the wind forecast |
| `learning` | `true`: nothing goes public |
| `video` | `false`: all-day video off |

## Deploy

1. Commit with the GitHub noreply address (`git -c user.email=<id>+<user>@users.noreply.github.com commit …`), push.
2. On the Jetson: `git fetch -q https://github.com/<owner>/<repo>.git +main:refs/remotes/origin/main && git merge -q --ff-only origin/main`.
3. Restart `kitecam-labeler` freely. Use the sequence under [Platform](#platform) to restart the camera server. In daylight, allow about two minutes for exposure to settle and GPU search to collect its reference frames.
4. Test risky changes first: Flask's test client on a copy of the DB, or a replay.

## Operations, security, privacy

- Ports 22, 5000, 5001 are LAN only; the tunnel is the only way in from the internet. No router port forwards.
- cloudflared updates with `apt upgrade`; a rollback binary is in `/usr/local/lib/`.
- Ubuntu 18.04 is past standard support; Ubuntu Pro (ESM) isn't attached.
- Labels are the valuable data: `mise run sync` keeps a copy on the laptop.
- Privacy: the public crop and the blurred `PRIVATE` block keep neighbours' terraces out. Kiters are a few pixels, not identifiable. Clips go after 7 days. Samples, labels, tracks and wind stay on the Jetson. Recognising friends by kite colour would publish when they're out: keep that LAN-only or ask them.

## Working agreements

- Don't break the public page; make changes additive.
- Don't upgrade the OS or JetPack, or replace the system Python.
- Ask before long or risky operations (reflashing, deleting data, large downloads) and before `sudo` beyond the service restarts above.
- Never edit code on the Jetson; deploy as above.
- Keep this file current and short.

## Next steps

1. Label daily until ~22 Dec 2026, then less: the queue now shows only what the model is unsure of. Retrain after busy or unusual days (boats, dusk, new light).
2. Then switch video off (`"video": false`) and turn it on for a day when a new model needs a replay test.
3. Retrain the search net on new-lens data, tested as a pair with the CNN. Its training and GPU-export scripts are still outside the repo, on the laptop (`~/kitecam-data/work/search`, `work/gpu`, `work/test_golive.py`, weights `v1-v4.pt`, live engine from v3): bring them into `kitecam/train/` first, as was done for the CNN.
4. Exposure went from −1 to 0 EV on 15 Dec 2026: check a sunny afternoon's samples for clipped glints and sails, and watch detection, since models up to r10b learned from −1 crops; the next retrain mixes in labels at 0.
5. Spot conditions from tracks (kites per zone, speed, jumps) and wind, for a status line.
6. Optional: Ubuntu Pro; pushing to Cloudflare R2 so nothing inbound reaches the Jetson.
