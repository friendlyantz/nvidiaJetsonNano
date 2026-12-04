# Handover: Kite Detection on Jetson Nano Weather Cam

> For Claude Code. Read this whole file first. Then set up the deploy workflow in **§12** (with the user's approval), and start **Milestone 0**: look at the existing code and fill in the "Unknowns" table below before you change anything.
>
> **Setup:** Claude Code runs on the user's laptop. The git repo on the laptop is the source of truth. The Nano is reached over SSH as `nano` and only ever gets deployed copies of the code.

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
| Storage free (SD card size) | `df -h` | 183 GB card, ~154 GB free. Swap: 2× ~1 GB zram, no swapfile yet. |
| How the server is started (manual, systemd, cron) | `systemctl list-units`, crontab | systemd `onlycams-server.service` (User=anton, Restart=always) runs `webcam/app.py` from a git checkout in `~/code/friendlyantz/nvidiaJetsonNano`. User crontab stops it at 21:00 and starts it at 07:00. `cloudflared.service` tunnels the public hostname to `localhost:5000`. |
| Camera distance to the kite zone (affects object size) | Ask the user / look at a sample frame | Balcony overlooking the bay; the water is a thin band at the horizon. The fisheye gives ~20 px per degree, so a 12 m kite 1 km out is only ~10–15 px. See §4.1. |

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
- Grab 10–20 sample frames from the camera into `samples/` (some with kites, some empty, different light). **In progress:** `app.py` saves a clean full-sensor frame every 60 s to `/srv/kitecam/samples/YYYY-MM-DD/` (~1.3 MB each, ~1 GB/day while running 07:00–21:00). Pick frames with kites from there.

### M1: Standalone detector on sample images
- Pull and run the JP4 Ultralytics container with `--runtime=nvidia`.
- Run a nano model (`yolo26n.pt`, or `yolo11n.pt`/`yolov8n.pt` if the JP4 image's version needs it) on `samples/` with `classes=[33]`.
- Export to TensorRT **on the Nano itself** (engines aren't portable): `format="engine", half=True`. Try `imgsz=640`, and if kites are small/far, also 960 or tiling (see §7).
- Measure: inference ms per frame, RAM use, and recall on the sample frames. Write the numbers into this file.

### M2: Live loop + server integration
- Capture thread + detector loop as in §5, writing `latest_annotated.jpg` and `status.json`.
- Add the count overlay and `/api/status` to the existing server. Keep its current behavior working.
- Package as a Docker service with `--restart unless-stopped` (or a systemd unit) so it survives reboots.

### M3: Stable counts + history
- Smooth counts: median over the last N frames (e.g. 10) so one flicker doesn't change the number.
- Every minute, store the median into SQLite. Add `/api/history?hours=24` and a simple chart on the page.
- Only run detection during daylight (compute sunrise/sunset from lat/lon) to save power and avoid night false positives.

### M4: Alerts
- Alert when the smoothed count ≥ `THRESHOLD` (default 3) for ≥ `HOLD_MIN` minutes (default 5).
- Cooldown (e.g. 2 h) and re-arm only after the count drops below `THRESHOLD - 1` (hysteresis).
- Start with ntfy.sh (a single HTTP POST). Telegram bot is optional. Keep tokens in an `.env` file, never in git.
- Attach the annotated snapshot to the alert if the channel supports it.

### M5: Wind correlation (nice to have)
- Each minute, fetch wind speed, gusts and direction for the spot (e.g. the free Open-Meteo API, or the user's own weather station if the weather cam has one) and store them next to the counts.
- Later: show "kites vs wind" on the page, and eventually predict good sessions.

### M6: Custom model (only if M1–M3 recall isn't good enough)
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

## 9. Definition of done (v1)

- [ ] Detector runs on boot without manual steps
- [ ] Web page shows the annotated image + smoothed kite count, refreshed ≥ every 10 s
- [ ] `/api/status` and `/api/history` work
- [ ] 24 h of counts logged to SQLite
- [ ] Alert fires once per session with cooldown, tested end-to-end
- [ ] RAM stays < 3.5 GB, board temp stays reasonable under continuous load (record `tegrastats` numbers here)
- [ ] README section: how to start/stop, config variables, where the files live

## 10. Config variables (suggested `.env`)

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
- Never edit code directly on the Nano. Change it in the local repo, commit, then run `./deploy.sh`.
- Only use `sudo` on the Nano after asking the user first.

## 12. Development and deployment workflow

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
