# Kite cam on a Jetson Nano

A public weather cam for a kite spot, running on a Jetson Nano behind a window. The page shows the live view with boxes around kites, how many kites were out yesterday and today, and clips of recent kiters. It sends a push notification when people are kiting and reports the kite count to [Bora](https://bora.au), a wind map.

Kites are small in the picture (about 15–20 px since the 13 Dec 2026 lens), so stock detectors (COCO/YOLO "kite") don't work. Hand-written rules and a small search net on the GPU suggest spots; a small CNN trained on hand labels decides which are kites.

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
| Camera | IMX219 on CAM0, full sensor 3264×2464 at ~2 fps via `nvarguscamerasrc`, `EXPOSURE_EV` −1. Narrower M12 lens since 13 Dec 2026, fitted turned 16.9° (`ROTATE_DEG`, every frame is levelled) |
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
| `:5001/` | labelling: tap kite / rider / wing / unsure, Save marks the rest not kite. Shows only crops the model is unsure of (P 0.02–0.98) plus 1 in 20 of the rest as a check; **show all** lists everything. **where** re-centres an off-centre kite. Review mode lists "not kite" by score |
| `:5001/add` | click in a kite the finder missed |
| `:5001/tracks` | day map of tracks, kites per zone, wind |

## How detection works

```
camera frame (levelled)
   ├─► rules (CPU): dots that stand out ───────────────┐
   └─► search net (GPU): up to 10 spots, whole band ────┤
                                                        ▼
                    kite CNN scores a crop of each spot (CPU)
                                                        ▼
            tracker: seen over 3+ s, P ≥ 0.9, moved ≥ px(10)
                                                        ▼
                 box on the public view, clip, alerts, Bora
```

- **Checks** run back to back while the sun is above −2°: ~1.5 s each on the new lens (`LIVE_CHECK_S` 0.5 is the floor). Rules count seconds, not checks.
- **Rules finder** (`finder.py`): colour or darkness standing out from a local median inside the water area, sizes scaled by `px()`.
- **Search net** (`search.py`, `/srv/kitecam/models/search.trt`): a small fully-convolutional net, ~200 ms per check on the GPU. Trained on the old lens; the band is shrunk by `VIEW_SCALE` to match. It only suggests: the CNN and tracker still decide. Off: `LIVE_SEARCH = False` or remove the engine.
- **Kite CNN** (`/srv/kitecam/models/kite.onnx`, `cv2.dnn`): sees a 150 px cut shrunk to 64×64. A new file is picked up live, no restart.
- **Clips** (`data/clips/`): ≥ 4 hits over ≥ 3 s, P ≥ 0.9 (`CLIP_MIN_P`; 0.7 until sails got through on 15 Dec 2026), moved, inside the public view; one per kite per 3 min. Kept 7 days, at most 1,000.
- **Tracks** (`data/tracks.db`): every track seen twice with its path and P; tracks under P 0.2 aren't logged.
- **Learning mode** (`"learning": true` in config.json, for days after a camera change): detection and labelling go on, nothing goes public.
- **Samples** (`samples/`): a band of the water once a minute (+ a full frame hourly). The labeller runs the rules on each, adds up to 10 likely kites from the live finder and 4 search-net spots, and saves crops to `data/candidates/`, labels in `data/kitecam.db` (0 not kite, 1 kite, 2 unsure, 3 rider, 4 wing; label finely, merge later).
- **All-day video** (`video/`): every daylight frame of the band, hardware H.265 at QP 15, one file an hour plus a `.txt` of frame times. Oldest days go to stay under 80 GB with 30 GB free. `"video": false` in config.json stops it (no restart). For replaying days through the detector.
- **Alerts**: one ntfy "Kiters on the water" per session (2 kite tracks within 15 min, P ≥ 0.9, `notify.MIN_P`), "Getting busy" on +2 kites, max one per 15 min. Bora gets the kite count once a minute. `camwatch.py` sends a private alert if no sample is saved for 10 min in daylight.
- **Wind** (`data/wind.db`): station observations every 10 min, and an hourly Open-Meteo forecast for a point on the water, both polled by the labeller; drawn behind the Kites out bars (`wind_bins()`, `forecast_bins()` in `app.py`). The forecast is scaled to match the station's last 3 hours, since the model reads lighter than the shore.

## Models

Trained on the laptop (Apple M1). One training at a time and at most two replays, or the laptop runs out of memory. Data and experiments live in `~/kitecam-data/`, outside the repo.

| Task | Does |
|---|---|
| `mise run sync` | labels, crops and DBs from the Jetson to `~/kitecam-data/` |
| `mise run train` / `check <day>` | train the CNN on all labels / without one day, to test on it |
| `mise run video <day> [HH]` | copy video (~2.3 GB an hour) for replays |
| `mise run replay …` | replay video through the live detector, comparing models |
| `mise run deploy` / `rollback` | make a model live (keeps `kite.prev.onnx`) / go back |

The Jetson's address goes in an untracked `mise.local.toml` (`KITECAM_HOST`).

**Live now:** CNN r10b (`bd520289`, 15 Dec 2026): all labels (~3,800 kites) plus mined not-kite crops, with 492 mined sails (racing dinghies, a sailing school, the moored fleet) drawn as 15% of training on their own, so they aren't lost among ~77,000 easy not-kites. Search net v3 (old-lens data).

**Picking a version.** Newer isn't automatically better. Before a deploy:
1. Train a copy that holds out the newest labels and compare it with the live model on them (kites kept, not-kites passed at P ≥ 0.7).
2. Replay new-lens video next to the live model: a sailboat hour, a quiet hour and a kite hour. Count clips, then look at the frames of every clip that differs.
3. Deploy only if it's no worse on boats and not clearly worse on kites.

Lessons so far:
- More kite labels made r8 box green spinnakers. Mining that model's own high scores on a kite-free sailboat hour as not-kite (r9) fixed it without losing kites. A sailing school's dinghies the next day needed the same (r10).
- Giving mined sails their own share of training (r10b) cut false clips most, but costs far kites: a dial to test, not a free win.
- Mine only what's on the water. Something in open sky may be a kite: ask before calling it not-kite.
- Labels on new days, light and boat traffic teach far more than more of the same.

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
3. Restart `kitecam-labeler` freely; restart the camera server only with the sequence under [Platform](#platform). Detection resumes ~75–90 s later.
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
3. Retrain the search net on new-lens data, tested as a pair with the CNN.
4. Speed: checks take ~1.5 s on the new lens; a half-resolution background for the rules finder would win most of it back.
5. Spot conditions from tracks (kites per zone, speed, jumps) and wind, for a status line.
6. Optional: Ubuntu Pro; pushing to Cloudflare R2 so nothing inbound reaches the Jetson.
