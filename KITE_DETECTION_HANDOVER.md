# Handover: Kite Detection on Jetson Nano Weather Cam

> For Claude Code. **Start with §0**: it describes what is actually built and running. The rest of the file is the original plan plus findings; sections marked *Historical* were superseded and are kept for context.
>
> **Setup:** Claude Code runs on the user's laptop. The git repo on the laptop is the source of truth. The Jetson has a git checkout of the same repo and only ever gets code by fast-forwarding to what was pushed (see §0.6). The repo is public: never commit the spot's location, station names/IDs, LAN addresses or secrets.

## 0. Current state (2026-12-05): read this first

The original plan (COCO/YOLO in the Ultralytics Docker image, §3, §5, M1–M2, §10, §12.3–12.5) was dropped: on this fisheye lens a kite is ~6–9 px, too small for stock detectors (§4.2). Instead everything runs on the host's JetPack 4.4.1 with plain Python 3.6 + OpenCV: a hand-made candidate finder, a labelling page, a rule-based live detector, and later a small classifier trained on our own labels. No Docker, no `deploy.sh`.

### 0.1 Services on the Jetson

| Service | Code | Port | Reachable from | Does |
|---|---|---|---|---|
| `onlycams-server` (systemd) | `webcam/app.py` | 5000 | internet via the Cloudflare tunnel (allowlisted paths only, §0.2), and the LAN | owns the CSI camera (full sensor, ~2 fps); public view (crop, text, PayID bar bottom-right, green boxes on confirmed kites); live detection; kite clips; track log; training samples |
| `kitecam-labeler` (systemd) | `kitecam/labeler.py` | 5001 | LAN only (not on the tunnel) | candidate finder on the samples; labelling page; Tracks page; wind poller |
| `cloudflared` (systemd) | Cloudflare package, 2026.12.0 | – | outbound only | tunnels the public hostname to `localhost:5000` |
| user crontab | – | – | – | stops the camera server 21:00, starts it 07:00 |

The unit file for the labeller is in the repo (`kitecam/kitecam-labeler.service`, `Nice=10`). Restarting the labeller is always safe (it never touches the camera); restarting the camera server releases the camera cleanly (SIGTERM handler).

### 0.2 Public page and caching (why a crowd can't hurt the home connection)

Only these paths answer through the tunnel (`PUBLIC_PATHS` / `PUBLIC_CLIP` in `app.py`); `/stream` and `/preview` redirect outsiders to `/live`; everything else is 404 from outside, including routes added later unless listed:

| Path | Cache | Notes |
|---|---|---|
| `/`, `/live` | `max-age=30`, cached by a Cloudflare **Cache Rule** (host + path, edge TTL from the header, browser TTL respects origin) | the page; refreshes the image every 3 s with a crossfade; footer links from config (§0.5) |
| `/latest.jpg?t=<3 s slot>` | `max-age=3` | every viewer asks for the same slot URL, so Cloudflare fetches one image per slot |
| `/kites/recent.js?t=<30 s slot>` | `max-age=30` | JSON list of the last 3 clips; `.js` because Cloudflare caches by extension and skips `.json` |
| `/kites/<day>/<HHMMSS_x>.gif` | `max-age=86400, immutable` | kite clips |

`off_slot()` redirects made-up `?t=` values or extra parameters to the current slot, so nobody can skip the cache. Tiered Cache is on. Measured: the Flask dev server does ~200 uncached requests/s; with the caching above, home upload stays ~0.3 Mbit/s whatever the number of viewers. Cloudflare only fetches when someone is watching. Free-plan terms forbid serving video/large files through the CDN, which is why the page is JPEG snapshots plus small GIF clips (a whole-view animated GIF was ~3 MB per 5 s and rejected).

### 0.3 LAN-only tools

| URL (Jetson LAN address) | What |
|---|---|
| `:5000/stream` | full-rate MJPEG of the public view (focusing the lens, testing) |
| `:5000/preview` | public view about once a second with green (confirmed) / yellow (maybe) boxes, the search area, zones, areas, status line and the latest station wind |
| `:5000/tracks.json` | latest 50 tracks summarised |
| `:5001/` | labelling page: tap kite / rider / wing / unsure, save = rest not kite; review mode for "not kite" sorted by score; per-day "nobody kiting" button; **Show search area** (`/area.jpg`) |
| `:5001/tracks` | Tracks page: day map of tracks coloured by station wind, kites per 10 min stacked by zone, wind chart on the same time axis, tables |

### 0.4 Data pipeline (files under `/srv/kitecam/`)

- **Samples** (`samples/YYYY-MM-DD/`): once a minute in daylight, only a band around the water area (`HHMMSS_band_X_Y.jpg`, ~160 KB, aligned to the 16 px JPEG grid) plus one full frame an hour. ~150 MB/day (154 GB free). `finder.load_frame()` puts a band back on a full-size black frame so all coordinates stay full-frame.
- **Candidate finder** (`kitecam/finder.py`): Lab colour/darkness stand-out vs a 21 px local median, inside the water polygon; drop what stood out at the same spot in the previous sample; size ≥ 4 px; busy marking. The labeller runs it once a minute and keeps 64×64 crops (now + a minute earlier) in `data/candidates/`, labels in `data/kitecam.db`.
- **Labels**: 0 not kite, 1 kite, 2 unsure (excluded from training), 3 rider (person on the water, usually the dark dot near a kite), 4 wing (handheld wing or sail at the rider: wing foilers, windsurfers; a kite foiler's kite is a kite). Labels can be merged at training time but never split, so label finely. As of 2026-12-05: 316 kite, 178 rider, 1,176 not kite, 121 unsure, 0 wing, all from one overcast afternoon.
- **Live detection** (`finder.LiveDetector`, in `app.py`): about once a second, after a 60 s auto-exposure settle, paused when the sun is below −2° (`kitecam/sun.py`). A kite = score ≥ 5, area ≥ 10 px, long side ≥ 5 px, new compared with 15 s earlier, seen in 2 checks in a row. Tuned by replaying a 4-minute recording (`data/recordings/`): all 17 tracks were kites, boxes 32% of the time. It still boxes riders sometimes, so the public page says "kiters", and boxes carry no text.
- **Clips** (`data/clips/`): a GIF per track with ≥ 4 hits (≤ 10 frames at 1 per second, played 2×; 63 colours plus a reserved green marker), ~100–250 KB, deleted after 24 h; the newest 3 show as "Recent kiters".
- **Tracks** (`data/tracks.db`): every confirmed track, path `[t, x, y, w, h, score]` per check, the `water.json` version it belongs to, and its clip.
- **Wind** (`data/wind.db`): the labeller polls a BOM state observations XML over anonymous FTP every 10 min in daylight (BOM's per-station web pages refuse scripts). **Not shown publicly**: BOM's terms make content without a stated CC BY licence personal-use only ("must not supply it to any other person"), and this feed has none. The public page links to wind sites instead. If BOM permission is ever sought, mention the page's donation buttons (Ko-fi, PayID).

### 0.5 Configuration

- `kitecam/water.json` (in git, pixel coordinates only): the search polygon (follows the curved horizon with 10–25 px of sky for kites above the far shore; stays ~10 px clear of rooftops and the beach fence), `valid_from` (time of the last camera move; older frames are ignored), `zones` (left/middle/right by x, for "how far upwind") and `areas` (named polygons that may overlap zones, e.g. the foil area, used as context, not identity). Both services reload it on change, no restart needed. After moving the camera: redraw it, set `valid_from`, and redo `CROP_H`/`CROP_W` in `app.py`.
- `/srv/kitecam/config.json` (on the Jetson only, never in git, because it names the spot): `wind` (feed URL, station WMO id, name), `location` (lat/lon for sunrise/sunset), `links` (public footer links, label + URL).

### 0.6 Deploy and test

1. Commit on the laptop with the GitHub noreply address (`git -c user.email=<id>+<user>@users.noreply.github.com commit ...`; the private address is rejected by GitHub), push.
2. On the Jetson: `git fetch -q https://github.com/<owner>/<repo>.git +main:refs/remotes/origin/main && git merge --ff-only origin/main` (no GitHub SSH key there; git 2.17).
3. `sudo systemctl restart onlycams-server` and/or `kitecam-labeler`. After a camera-server restart, detection resumes after ~75–90 s.
4. Test risky changes first on a copy under `/tmp` on the Jetson: import the module and use Flask's test client (`environ_base={"REMOTE_ADDR": ...}`, header `CF-Connecting-IP` to simulate tunnel traffic), or replay `data/recordings/` through the finder. Clean up `/tmp` afterwards.

### 0.7 Operations and security

- SSH key-only; passwordless sudo for the app user. Ports 22/5000/5001 listen on the LAN only; the internet path is the tunnel alone (check the router has no port forwards).
- cloudflared comes from Cloudflare's apt repo (`apt upgrade` updates it; the unit keeps `--no-autoupdate`); rollback binary `/usr/local/lib/cloudflared-2024.2.0`.
- Ubuntu 18.04 is past standard support; Ubuntu Pro (free for personal use) would add ESM security updates. Not attached yet.
- Power: ~1.8 W normal, ~5 W with all four cores busy (4.94 V on the micro-USB supply). CPU ~10% of the board; camera server ~30% of one core with detection.
- SD card writes ~2–4 GB/day before the band change, now much less; the card (2018, 200 GB) is fine for years. Labels are the valuable part: back up `data/kitecam.db` and `data/candidates/` off the Jetson.

### 0.8 Next steps

1. Keep labelling on different days, light and wind (including wings).
2. Train a small crop classifier (kite / rider / wing / not) on the laptop; split train/test by time, not randomly (neighbouring minutes are near-duplicates); export ONNX; run with `cv2.dnn` on the Jetson; check on `/preview` before replacing the score rule; sort the labelling page by the model's probability.
3. Spot conditions, step 2: 10-minute measurements (kites per zone, share in areas, sideways speed, jumps) → rules that show a status with its evidence, plus "what's it like now" feedback buttons on `/preview`; tune against the feedback and station wind; then public, without BOM data unless permitted. Jumps need checking on a recording first (maybe 2 Hz tracking). User's spot knowledge: kites slow and on the right = launching/waiting for wind; riding the middle or reaching the pier = freeriding; big jumps = strong (but non-jumpers freeride in strong wind too); foilers and learners use the foil area and get going in lighter wind.
4. Optional: BOM permission to show wind publicly; Ubuntu Pro; a zoom lens or second camera on CAM1 (biggest recall gain); Jetson pushing to Cloudflare R2 so nothing inbound reaches it.

## 1. Goal

There is already a Python web server on a Jetson Nano that streams a beach/weather camera image. The goal is to add on-device detection of kites, kitesurfers and kiteboarders, so the page can show:

- a live count of kites in the air ("6 kites up right now")
- an annotated image with bounding boxes
- a history of counts over time
- a push alert when the count goes over a threshold (meaning it's a good session)

Out of scope for now: the rover kit. It's a separate project and is parked.

## 2. Hardware and platform facts (don't fight these)

| Item | Fact |
|---|---|
| Board | Original NVIDIA Jetson Nano (2019, Maxwell GPU, 4 GB shared RAM) |
| Max JetPack | **JetPack 4.x only** (4.6.x). JetPack 5/6/7 do **not** support this board. |
| OS / Python | Ubuntu 18.04, system Python 3.6. PyTorch wheels for JP4 are 3.6 only. |
| Known trap | Current `ultralytics` needs Python >3.7, which clashes with JP4 PyTorch. **Don't try to pip install it on the host.** |
| Recommended path | Use the official Ultralytics JetPack 4 Docker image: `ultralytics/ultralytics:latest-jetson-jetpack4` |
| Run flags | `sudo docker run -it --ipc=host --runtime=nvidia ...` |
| Memory | 4 GB is shared by CPU and GPU. Add swap (4–8 GB swapfile) before building TensorRT engines. |
| Power | Use a 5V/4A barrel jack supply, then `sudo nvpmodel -m 0` (MAXN) and `sudo jetson_clocks`. Check thermals with `tegrastats`. |

## 3. Key insight: no training needed to start

> *Historical.* Disproved for this lens: kites are ~6–9 px (§4.2). Kept for context.

The pretrained COCO models already include the classes we need (Ultralytics class IDs):

| ID | Class | Use |
|---|---|---|
| 33 | `kite` | **Primary signal.** Kites against the sky are high-contrast and fairly easy to detect. |
| 37 | `surfboard` | Sometimes fires on kiteboards. Secondary. |
| 0 | `person` | Riders on the water. Secondary, and noisy because of people on the beach. |

Filter inference to `classes=[33]` first (optionally `[0, 33, 37]`) to cut post-processing cost and false positives.

## 4. Unknowns: Claude Code should resolve these first

| Question | How to find out | Answer |
|---|---|---|
| Exact JetPack / L4T version | `cat /etc/nv_tegra_release`, `dpkg -l nvidia-jetpack` | **JetPack 4.4.1 (L4T R32.4.4)**: CUDA 10.2, cuDNN 8.0, TensorRT 7.1.3. `nvidia-jetpack` meta-package not installed. Ubuntu 18.04.6, Python 3.6.9. |
| Web server framework (Flask? FastAPI? http.server?) | Read the existing server code | Flask 2.0.3 dev server, `webcam/app.py`, port 5000. OpenCV 4.1.1 (NVIDIA build, has GStreamer). |
| Camera type (USB / CSI ribbon / IP-RTSP) and resolution | Code + `v4l2-ctl --list-devices` | CSI ribbon, IMX219 sensor (Pi Camera v2 type) with a ~160° fisheye lens, on CAM0 (`/dev/video0`). CAM1 is free. Full sensor 3264×2464. |
| How frames are captured now (OpenCV? GStreamer? snapshot URL?) | Read code | OpenCV `VideoCapture` on a GStreamer `nvarguscamerasrc` pipeline (needs `nvargus-daemon`), capture thread in `app.py`, ~2 fps. |
| Is Docker + nvidia runtime installed? | `docker info \| grep -i runtime` | Yes: Docker 20.10.21, nvidia-container-runtime 3.1.0, nvidia-docker2 2.2.0. User `anton` is **not** in the `docker` group. |
| Storage free (SD card size) | `df -h` | 183 GB card, ~154 GB free. Swap: 2× ~1 GB zram, no swapfile yet. Samples now ~150 MB/day (§0.4). |
| How the server is started (manual, systemd, cron) | `systemctl list-units`, crontab | systemd `onlycams-server.service` (User=anton, Restart=always) runs `webcam/app.py` from a git checkout in `~/code/friendlyantz/nvidiaJetsonNano`. User crontab stops it at 21:00 and starts it at 07:00. `cloudflared.service` tunnels the public hostname to `localhost:5000`. |
| Camera distance to the kite zone (affects object size) | Ask the user / look at a sample frame | Overlooking the bay; the water is a thin band at the horizon. Since 2026-12-04 ~13:13 the camera is indoors behind a window (lens close to the glass helps against reflections). The fisheye gives ~20 px per degree; a real kite measured ~6×9 px. See §4.1–4.2. |

### 4.1 Findings that change the plan (M0, 2026-12-04)

- **JetPack vs the Docker image.** `ultralytics/ultralytics:latest-jetson-jetpack4` is built on `l4t-cuda:10.2.460` (JetPack 4.6.1) with TensorRT 8.2 Python wheels. On JetPack 4 the nvidia runtime mounts the *host's* CUDA/cuDNN/TensorRT, which here are TensorRT 7.1.3 / cuDNN 8.0, so TensorRT export will likely fail. Untested (multi-GB pull). Options: (a) **recommended:** new SD card with JetPack 4.6.1, then apt to the latest R32.7.x, keeping the current card as a backup; (b) try the container on 4.4.1; (c) NVIDIA `jetson-inference` natively on 4.4.1 (COCO SSD has `kite`, weaker on small objects). Note: 4.6 updates the board's QSPI boot firmware, so booting the old card again may need a firmware reflash.
- **The detector can't own this camera.** It's a CSI sensor behind NVIDIA's ISP (argus); `--device /dev/video0` gives raw Bayer, and the Ultralytics image has no `nvarguscamerasrc`. So `app.py` on the host stays the only camera user and writes frames to `/srv/kitecam/data/` for the detector. Drop `--device /dev/video0` from §12.4.
- **Bandwidth.** The public page must not stream MJPEG through the tunnel: every viewer costs home upload. `/live` + `/latest.jpg` (Cache-Control `max-age=5`, shared `?t=<interval>` URLs) let Cloudflare serve all viewers from cache; verified MISS → HIT. `/stream` (~1–2 Mbit/s per viewer after the busy-loop fix) is LAN only: requests through the tunnel (they carry `CF-Connecting-IP`) are redirected to `/live`.
- **Lens / zoom.** The fisheye is the main limit for recall. On the same IMX219 sensor, an M12 8 mm lens gives ~26° (~85 px for the 12 m kite at 1 km) and 16 mm ~13° (~170 px). Best option: a second IMX219 + telephoto lens on the free CAM1 port for detection, fisheye kept for the public view. The original Pi Camera v1.3 (OV5647) has no Jetson Nano driver.
- **Image tint.** Pink cast, strongest at the edges: the ISP tuning is for the stock lens. A vendor `camera_overrides.isp` for this lens should fix it.
- **Camera daemon gotcha.** If the camera process is killed while holding the camera, `nvargus-daemon` gets stuck ("Failed to create CameraProvider"). `app.py` now releases the camera on SIGTERM. Recovery: stop the server, `sudo systemctl restart nvargus-daemon`, start it.
- **Jetson quirks.** Remote login shell is zsh; git 2.17; no GitHub SSH key, so it pulls over HTTPS (public repo). Deploy today = push from the laptop, then fast-forward the checkout on the Jetson and restart the service.
- **Measured (full-sensor capture, 2026-12-04):** ~2 fps at 3264×2464, `app.py` ~22% of one CPU core and ~230 MB RSS; system 2.1 GB used of 3.9 GB; CPU/GPU ~21 °C (cool December morning; re-check under detector load and summer sun).

### 4.2 Kites are a few pixels: learn from our own frames (2026-12-04)

A real kitesurf kite measured **~6×9 px** in the full fisheye frame. COCO-style detectors (YOLO/SSD "kite") need roughly 20+ px and a visible shape, so §3 ("no training needed") doesn't hold for this lens. A JetPack upgrade doesn't help with that. Kites only appear against the water, below the horizon, moving across it. The camera is now indoors behind a window, so its view may shift a little.

The plan instead, all on the current JetPack 4.4.1 with no Docker:

1. **Candidate finder** (`kitecam/finder.py`): inside the water area (`kitecam/water.json`, redraw after moving the camera), flag pixels whose colour, or darkness, stands out from the local water median. Then drop anything that was already there in the previous sample a minute earlier (buoys, moored boats, shore), and mark spots that keep recurring as *busy* (swaying palms, marina masts). It catches the 6×9 px test kite; a quiet scene gives ~3 candidates/min.
2. **Labelling page** (`kitecam/labeler.py`, service `kitecam-labeler`, port 5001, LAN only): runs the finder on each new sample (once a minute; since 2026-12-04 only a band around the water area is saved, `HHMMSS_band_X_Y.jpg`, ~160 KB instead of 1.4 MB, plus one full frame an hour; `finder.load_frame` puts a band back on a full-size frame) and keeps 64×64 crops (now and a minute earlier) in `/srv/kitecam/data/`, with labels in SQLite. Tap the kites, save, and the rest of the page counts as not kites. There's also a "nobody kiting that day" bulk button.
3. **Live detection** (`finder.LiveDetector`, run by `webcam/app.py` about once a second on the raw frame, after a 60 s auto-exposure settle). A kite is a candidate with score ≥ 5, area ≥ 10 px and long side ≥ 5 px that is new compared with 15 s earlier and turns up in 2 checks in a row. Riders (2×3 px dots) are too small to count. The rule was tuned by recording `/stream` while kites were out and replaying variants offline. The recording is kept in `/srv/kitecam/data/recordings/`. Result: boxes 32% of the time, and all 17 tracks were kites. Confirmed kites get a green box in the public view. The LAN-only `/preview` also shows the maybes and the search area. Each track with ≥ 4 hits becomes a looping GIF clip (`/srv/kitecam/data/clips/`, ~100–250 KB, cached forever by Cloudflare). The newest 3 show on the public page.
4. **Spot conditions** (in progress). Tracks are logged to `/srv/kitecam/data/tracks.db`. The water is split into left/middle/right zones in `water.json`. `/tracks.json` (LAN only) summarises the latest tracks. Wind from a nearby official station (BOM, via its anonymous FTP observations feed, every 10 min) goes to `/srv/kitecam/data/wind.db` and shows on `/preview`. The station is set in `/srv/kitecam/config.json` on the Jetson and kept out of git, because it names the spot. Next: 10-minute measurements (zone shares, sideways speed, jumps) → a rule-based status with its evidence, plus feedback buttons on `/preview`. Tune against the feedback and the station wind before showing it publicly, with a BOM credit.
5. **Next:** this rule doesn't learn. Once there are a few hundred kite labels, train a small crop classifier (laptop or Colab), run it on the Jetson with OpenCV in place of the score rule, and show a kite count on `/live`. A zoom lens (§4.1) is still the biggest single improvement, and the same labelling setup carries over to it.

## 5. Target architecture

> *Historical.* The live system is described in §0. The idea of keeping slow work away from page loads survived: detection runs in its own thread on the newest frame, and pages read prepared results.

Keep the detector **separate from the web server** so slow inference never blocks page loads.

```
camera ──► capture thread (always keeps only the LATEST frame)
                 │
                 ▼
          detector loop (Docker, GPU, ~1–2 fps is plenty)
                 │  writes atomically (write tmp, then rename):
                 ├─► latest_annotated.jpg
                 ├─► status.json   {ts, kites, persons, boards, fps}
                 └─► counts.sqlite (one row per minute: median count)
                 │
                 ▼
          alert worker (threshold + hysteresis + cooldown) ──► ntfy / Telegram
                 │
existing web server ◄── reads the files above, adds:
   /                 page with image + count + chart
   /api/status       JSON passthrough of status.json
   /api/history      counts from sqlite
```

Notes:
- If the camera can only be opened by one process, the detector should own the camera and also write `latest_raw.jpg` for the server. **On this Jetson it's the other way round:** the host `app.py` owns the CSI camera and writes the frame for the detector (see §4.1).
- Use a shared host volume (e.g. `/srv/kitecam/`) mounted into the container.

## 6. Milestones

### M0: Discovery (no code changes)
- Fill in the Unknowns table (§4) and add your findings to this file. **Done 2026-12-04, see §4.1.**
- Grab 10–20 sample frames from the camera into `samples/` (some with kites, some empty, different light). **Done**, and now continuous: see §0.4.

### M1: Standalone detector on sample images
*Historical: replaced by the candidate finder + labels + rule-based live detector (§0.4).*
- Pull and run the JP4 Ultralytics container with `--runtime=nvidia`.
- Run a nano model (`yolo26n.pt`, or `yolo11n.pt`/`yolov8n.pt` if the JP4 image's version needs it) on `samples/` with `classes=[33]`.
- Export to TensorRT **on the Nano itself** (engines aren't portable): `format="engine", half=True`. Try `imgsz=640`, and if kites are small/far, also 960 or tiling (see §7).
- Measure: inference ms per frame, RAM use, and recall on the sample frames. Write the numbers into this file.

### M2: Live loop + server integration
*Done differently: live detection, boxes, clips and track log in `app.py` (§0.4).*
- Capture thread + detector loop as in §5, writing `latest_annotated.jpg` and `status.json`.
- Add the count overlay and `/api/status` to the existing server. Keep its current behavior working.
- Package as a Docker service with `--restart unless-stopped` (or a systemd unit) so it survives reboots.

### M3: Stable counts + history
*Partly done: two-checks-in-a-row smoothing, track log, Tracks page, daylight-only detection (`sun.py`). A per-minute kite count is not shown publicly yet.*
- Smooth counts: median over the last N frames (e.g. 10) so one flicker doesn't change the number.
- Every minute, store the median into SQLite. Add `/api/history?hours=24` and a simple chart on the page.
- Only run detection during daylight (compute sunrise/sunset from lat/lon) to save power and avoid night false positives.

### M4: Alerts
- Alert when the smoothed count ≥ `THRESHOLD` (default 3) for ≥ `HOLD_MIN` minutes (default 5).
- Cooldown (e.g. 2 h) and re-arm only after the count drops below `THRESHOLD - 1` (hysteresis).
- Start with ntfy.sh (a single HTTP POST). Telegram bot is optional. Keep tokens in an `.env` file, never in git.
- Attach the annotated snapshot to the alert if the channel supports it.

### M5: Wind correlation (nice to have)
*Done privately: station wind every 10 min in `wind.db`, shown on `/preview` and `/tracks` (not public, BOM terms; §0.4).*
- Each minute, fetch wind speed, gusts and direction for the spot (e.g. the free Open-Meteo API, or the user's own weather station if the weather cam has one) and store them next to the counts.
- Later: show "kites vs wind" on the page, and eventually predict good sessions.

### M6: Custom model (only if M1–M3 recall isn't good enough)
*This is now the main path (§0.8 step 2), with our own labelling page instead of CVAT/Roboflow.*
- Auto-save frames where detections are uncertain (conf 0.15–0.4) to `dataset/raw/` as an active-learning pool.
- Label offline (CVAT, Label Studio or Roboflow) with classes: `kite`, `rider`, `board`.
- **Train on a PC or Colab, not on the Nano.** Fine-tune from the nano model, export ONNX, then build the TensorRT engine on the Nano.

## 7. Detection tips specific to this scene

- **Small objects:** distant kites can be just a few pixels. If recall is poor at 640, try (a) a higher `imgsz`, (b) cropping to the sky/water region of interest before inference, or (c) tiling into 2–4 overlapping crops (SAHI-style). Measure the fps cost of each.
- **ROI mask:** ignore the beach/car park region for `person` to avoid counting walkers.
- **Confidence:** start at `conf=0.25` for kites. Tune using the sample set rather than guessing.
- **Glare/sunset:** expect worse results at low sun angles. Log a per-frame mean brightness to explain gaps.
- **Birds** can be mistaken for kites. Requiring a detection to persist across a few frames (the M3 smoothing) handles most of this.

## 8. Privacy / public stream

The stream shows people on a public beach. For the public page, consider blurring `person` boxes (cheap: Gaussian blur on the crop) and don't keep raw frames longer than needed. Saved training frames stay local.

Done so far: the public crop stops above a neighbour's rooftop terrace (people sit there); kites and riders are a few pixels, so nobody is identifiable; clips are deleted after 24 h; training frames, labels, tracks and wind stay on the Jetson. Showing friends' names by kite colour (a later idea) would publish when they're at the beach: keep that LAN-only or ask them.

## 9. Definition of done (v1)

- [ ] Detector runs on boot without manual steps
- [ ] Web page shows the annotated image + smoothed kite count, refreshed ≥ every 10 s
- [ ] `/api/status` and `/api/history` work
- [ ] 24 h of counts logged to SQLite
- [ ] Alert fires once per session with cooldown, tested end-to-end
- [ ] RAM stays < 3.5 GB, board temp stays reasonable under continuous load (record `tegrastats` numbers here)
- [ ] README section: how to start/stop, config variables, where the files live

## 10. Config variables (suggested `.env`)

> *Historical.* Real configuration: `kitecam/water.json` and `/srv/kitecam/config.json` (§0.5); tunables are constants at the top of `app.py`, `finder.py` and `labeler.py`.

```
CAMERA_SOURCE=/dev/video0        # or rtsp://... or http snapshot URL
DETECT_INTERVAL_S=1.0
MODEL_PATH=/models/yolo26n.engine
IMGSZ=640
CONF_KITE=0.25
CLASSES=33,0,37
ALERT_THRESHOLD=3
ALERT_HOLD_MIN=5
ALERT_COOLDOWN_MIN=120
NTFY_TOPIC=...
LAT=...
LON=...
DATA_DIR=/srv/kitecam
```

## 11. Working agreements for Claude Code

- Don't break the existing stream. Make changes additive and keep the old endpoint working.
- Don't upgrade the OS/JetPack or replace system Python on the Nano.
- Ask the user before any long or risky operation: reflashing, deleting files, large downloads over a metered connection.
- After each milestone, update §4/§6 in this file with what was found and measured.
- Never edit code directly on the Nano. Change it in the local repo, commit, push, then fast-forward the Jetson's checkout (§0.6). (There is no `deploy.sh`.)
- Only use `sudo` on the Nano after asking the user first. In practice the user approved `systemctl restart` of the two services as part of normal deploys, and asked for the labeller unit install and the cloudflared upgrade.

## 12. Development and deployment workflow

> *Historical (12.3–12.5 assumed Docker and rsync).* The real workflow is §0.6. 12.1's SSH key setup and `/srv/kitecam` folders were done.

### 12.1 One-time setup (the user does these, Claude can guide)

1. **Back up the SD card** to an image file before anything else (Balena Etcher / `dd` / Win32 Disk Imager "Read").
2. **SSH key login** from the laptop: `ssh-keygen -t ed25519` (if no key yet), then `ssh-copy-id <user>@<nano-ip>`.
3. **SSH alias** in `~/.ssh/config` on the laptop:
   ```
   Host nano
       HostName <nano-ip-or-hostname>
       User <user>
       IdentityFile ~/.ssh/id_ed25519
   ```
   Check that `ssh nano 'uname -a'` works without asking for a password.
4. **Optional but recommended:** a dedicated user on the Nano for Claude, in the `docker` group (so it can run Docker without sudo), with no broad sudo rights.
5. **Folders on the Nano:**
   `sudo mkdir -p /srv/kitecam/{app,models,data} && sudo chown -R <user>: /srv/kitecam`
6. **Secrets:** create `/srv/kitecam/app/.env` **on the Nano** (see §10). It's excluded from sync and from git.

### 12.2 Repo layout (suggested)

```
kitecam/
├── KITE_DETECTION_HANDOVER.md
├── deploy.sh
├── detector/          # capture + inference loop, writes status.json etc.
├── server/            # changes to the existing web server
├── docker/run.sh      # one-time container creation on the Nano
├── samples/           # local test frames (not deployed)
└── .gitignore         # .env, *.engine, *.pt, dataset/, samples/, __pycache__/
```

### 12.3 `deploy.sh` (on the laptop)

```bash
#!/usr/bin/env bash
# Sync code to the Nano and restart the detector container.
set -euo pipefail

HOST="${NANO_HOST:-nano}"
REMOTE_DIR="${REMOTE_DIR:-/srv/kitecam/app}"
CONTAINER="${CONTAINER:-kitecam}"

# Excluded files are never deleted on the Nano (no --delete-excluded),
# so .env and built TensorRT engines there are safe.
rsync -az --delete \
  --exclude '.git/' --exclude '__pycache__/' --exclude '*.pyc' \
  --exclude 'samples/' --exclude 'dataset/' \
  --exclude '*.engine' --exclude '*.pt' --exclude '.env' \
  ./ "$HOST:$REMOTE_DIR/"

ssh "$HOST" "docker restart $CONTAINER >/dev/null && sleep 5 && docker logs --tail 40 $CONTAINER"
```

Make it executable with `chmod +x deploy.sh`. A normal deploy takes a few seconds and doesn't rebuild the container.

### 12.4 One-time container creation (`docker/run.sh`, run on the Nano)

The code is **mounted** into the container, so redeploying never needs a rebuild:

```bash
docker run -d --name kitecam --restart unless-stopped \
  --runtime nvidia --ipc=host \
  -v /srv/kitecam:/srv/kitecam \
  --device /dev/video0 \
  --env-file /srv/kitecam/app/.env \
  -w /srv/kitecam/app \
  ultralytics/ultralytics:latest-jetson-jetpack4 \
  python3 detector/main.py
```

- Remove `--device /dev/video0` if the camera is an IP/RTSP or snapshot-URL source. Use `/dev/video1` etc. if that's what §4 finds.
- If extra pip packages are needed later, build a tiny derived image (`FROM ultralytics/ultralytics:latest-jetson-jetpack4` + `RUN pip install ...`). Don't install into the running container.
- Build TensorRT engines **inside this container on the Nano** and save them to `/srv/kitecam/models/`.

### 12.5 Everyday commands Claude may run (after the user approves them)

| Purpose | Command |
|---|---|
| Deploy + restart + show logs | `./deploy.sh` |
| Follow logs | `ssh nano 'docker logs -f --tail 50 kitecam'` |
| Current status | `ssh nano 'cat /srv/kitecam/data/status.json'` |
| Health / thermals | `ssh nano 'timeout 5 tegrastats'` and `ssh nano 'free -h; df -h /'` |
| Fetch annotated frame to inspect | `scp nano:/srv/kitecam/data/latest_annotated.jpg ./tmp/` |
| One-off test inside container | `ssh nano 'docker exec kitecam python3 detector/test_samples.py'` |

Claude Code should ask before anything outside this table: `sudo`, `apt`, deleting files, `docker rm`, changing systemd units, or rebooting.
