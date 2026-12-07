# Kite cam on a Jetson Nano

A public weather cam for a kite spot, running on a Jetson Nano behind a window. The page shows the live view with boxes around kites, how many kites were out yesterday and today, and clips of recent kiters. It also sends a push notification when people are kiting and reports the kite count to [Bora](https://bora.au), a wind map.

Kites are 6–9 px on the fisheye lens, so stock detectors (COCO/YOLO "kite") don't work. A colour finder picks out candidates, and a small CNN trained on hand labels decides which are kites.

> **This repo is public.** Never commit the spot's location, station names or IDs, LAN addresses or secrets. They live in `/srv/kitecam/config.json` on the Jetson (see [Configuration](#configuration)).

The laptop's git repo is the source of truth. The Jetson has a checkout of the same repo and only gets code by fast-forwarding to what was pushed ([Deploy and test](#deploy-and-test)).

## Layout

| Path | What |
|---|---|
| `webcam/app.py` | camera server: public view, live detection, clips, track log, training samples, all-day video, public page |
| `webcam/templates/` | `live.html` (the public page), `preview.html` (LAN-only detection view) |
| `webcam/static/` | app manifest, service worker and icons |
| `kitecam/finder.py` | candidate finder, live detector, kite model, zones |
| `kitecam/labeler.py` | labelling service: labelling page, Tracks page, wind poller; runs `notify.py` and `bora.py` |
| `kitecam/notify.py`, `kitecam/bora.py` | ntfy notifications, Bora push |
| `kitecam/sun.py` | sunrise and sunset, for when the camera and detection run |
| `kitecam/water.json` | search area, zones and areas, in pixels |
| `kitecam/kitecam-labeler.service` | systemd unit for the labeller |
| `kitecam/train/` | training (`train.py`), detector replays (`replay.py`), sync and model deploy (`jetson.sh`) |
| `mise.toml` | training and model tasks ([Kite model](#kite-model)) |
| `basics/`, `matPLotLib/`, `openCV/`, `webcam/app_*.py` | early experiments, not used |

## Platform

| Item | Fact |
|---|---|
| Board | Jetson Nano B01 (4 GB). JetPack 4.4.1 = L4T R32.4.4: CUDA 10.2, cuDNN 8.0, TensorRT 7.1.3. Ubuntu 18.04.6, Python 3.6.9, Flask 2.0.3, OpenCV 4.1.1 (NVIDIA build with GStreamer), Pillow 5.1. |
| Camera | IMX219 (Pi Camera v2 type) with a ~160° fisheye lens on CAM0; CAM1 is free. Full sensor 3264×2464 through GStreamer `nvarguscamerasrc` at ~2 fps, exposure −2 EV (`EXPOSURE_EV`) so the bay isn't overexposed by metering the room. Indoors, lens close to the glass. |
| Storage | 200 GB SD card; samples use ~150 MB a day, the all-day video ~12 GB a day (a week kept). |
| Power | 5–10 W at the wall. The micro-USB supply holds 4.94 V under full load. |
| Access | SSH, key only, as the app user (passwordless sudo). The login shell is zsh: keep one-liners POSIX or pipe scripts to `bash -s`. git 2.17, no GitHub SSH key (pulls over HTTPS). |

Gotchas:
- If the camera process is killed while holding the camera, `nvargus-daemon` gets stuck ("Failed to create CameraProvider"). `app.py` releases the camera on SIGTERM. To recover: stop the server, `sudo systemctl restart nvargus-daemon`, start it.
- Pink cast, strongest at the edges: the ISP tuning is for the stock lens.
- Auto-exposure takes about a minute to settle after the camera starts.

## Services

| Service | Code | Port | Reachable from | Does |
|---|---|---|---|---|
| `onlycams-server` | `webcam/app.py` | 5000 | the internet through the Cloudflare tunnel (allowlisted paths only), and the LAN | owns the camera; public view, live detection, clips, track log, training samples, all-day video |
| `kitecam-labeler` | `kitecam/labeler.py` | 5001 | LAN only | candidate finder on the samples, labelling page, Tracks page, wind poller, ntfy, Bora |
| `cloudflared` | Cloudflare apt package | – | outbound only | tunnels the public hostname to `localhost:5000` |

All three are systemd services. The labeller runs at `Nice=10` and never touches the camera, so restarting it is always safe.

The camera sleeps from dusk to first light (sun 6° below the horizon, `sun.CAMERA_ELEVATION`) while the server and page stay up. Overnight the page shows the last daylight picture, dimmed, with "Camera sleeping until <first light>".

## Public page

`/` and `/live` show:

- the live view, refreshed every 3 s with a crossfade. It's a crop of the bay with the time, a PayID bar, and the area right of the chimneys blurred. Kites get thin corner brackets labelled with the model's confidence ("97%", capped at 99%). While kites are boxed, the server publishes the frame it checked, so the boxes sit on the kites. On screens up to 760 px wide the picture shows 2.2× larger and scrolls sideways, with a bar under it showing (and moving) which part is in view; a tap switches to the whole view and back, and the choice is remembered in the browser;
- **Kites out**: two rows, yesterday and today, first light to dusk. Each row shows the most kites out at once in each 10 minutes, counted the same way as the notifications, and only sessions of 2+ tracks. Under it is today's kite-time by zone (pier, middle, shore);
- **Recent kiters**: the newest 3 clips, with a date once they're older than a day;
- **What it costs to run**: equipment, electricity and beer hours, set at the top of the section in `live.html`; the electricity and beer counters tick while it's open;
- wind links in the footer, from the config file.

It installs as an app (Add to Home Screen). The service worker only steps in when the page can't load, showing "The camera can't be reached" and retrying.

### What's public, and caching

Only these paths answer through the tunnel (`PUBLIC_PATHS` / `PUBLIC_CLIP` in `app.py`). `/stream` and `/preview` redirect outsiders to `/live`. Everything else is a 404 from outside, including any route added later unless it's listed.

| Path | Cache | Notes |
|---|---|---|
| `/`, `/live` | `max-age=30`; Cloudflare caches it through a Cache Rule (host + path, edge TTL from the header) | the page |
| `/latest.jpg?t=<3 s slot>` | `max-age=3` | every viewer asks for the same slot, so Cloudflare fetches one image per slot |
| `/kites/recent.js?t=<30 s slot>` | `max-age=30` | JSON: the newest clips and the Kites out strip. `.js` because Cloudflare caches by extension and skips `.json` |
| `/kites/<day>/<HHMMSS_x>.gif` | `max-age=604800, immutable` | kite clips |
| `/manifest.webmanifest`, `/sw.js`, icons | `no-cache` for the manifest and service worker, a day for icons | the installable app |

`off_slot()` redirects made-up `?t=` values or extra parameters to the current slot, so nobody can skip the cache. Tiered Cache is on. With this caching, home upload stays at ~0.3 Mbit/s whatever the number of viewers, and Cloudflare only fetches while someone is watching. Cloudflare's free plan forbids serving video or large files through the CDN, so the page uses JPEG snapshots and small GIF clips only.

## LAN-only tools

| URL (Jetson's LAN address) | What |
|---|---|
| `:5000/stream` | full-rate MJPEG of the public view, for focusing and testing |
| `:5000/preview` | the public view about once a second with green (kite) and yellow (maybe, or turned down by the model) boxes, each with P(kite); search area, zones, areas and latest station wind |
| `:5000/tracks.json` | the latest 50 tracks, summarised |
| `:5001/` | labelling page: tap kite / rider / wing / unsure, and Save marks the rest not kite. Each page holds the 48 crops the model is least sure about (P nearest 0.5, shown on each crop, rescored after each model deploy), shown with its likely kites first and a divider before its likely not-kites, since a 10% and a 90% are equally unsure. Review mode lists "not kite" by score. A per-day "nobody kiting" button. **Show search area** opens `/area.jpg`. A tile's **where** shows the spot wider (`/around/<id>.png`): tap a kite that sits off-centre and a crop centred on it is saved (like `/add`), and the tile turns unsure so its off-centre crop stays out of training |
| `:5001/add` | add a kite the finder missed (mostly white kites against the far shore): click it on a recent sample at full size, pick a label and save. A click within 6 px of a finder candidate relabels that one instead |
| `:5001/tracks` | Tracks page: day map of tracks coloured by station wind, kites per 10 min by zone, wind chart on the same time axis, tables |

## How detection works

Data lives under `/srv/kitecam/` on the Jetson.

- **Samples** (`samples/YYYY-MM-DD/`): once a minute in daylight, a band around the water area (`HHMMSS_band_X_Y.jpg`, ~160 KB), plus one full frame an hour for redrawing the area. `finder.load_frame()` puts a band back on a full-size black frame, so coordinates stay full-frame.
- **All-day video** (`video/YYYY-MM-DD/`): every camera frame (~2 fps) in daylight, raw (no text, boxes or blur), of the same band rounded up to 16 px blocks. It's for replaying whole days through the detector and for training. Hardware H.265 at constant quality `VIDEO_QP` 15, one bare `.h265` file an hour (`HHMMSS_band_X_Y.h265`) plus a `.txt` with each frame's Unix time. That's ~1.7 Mbit/s, ~12 GB a day. The oldest days are deleted to stay under 80 GB and keep 30 GB free (`VIDEO_KEEP_GB`, `VIDEO_MIN_FREE_GB`). `mise run video YYYY-MM-DD [HH]` copies a day or an hour to `~/kitecam-data/video/`; `mise run sync` leaves video alone. QP 15 was picked on 7 Dec's 1,222 labelled kites: it changed the model's P about as much as JPEG q90 does, and QP 24 lost 4× as many kites. The colour conversion runs on the CPU, because the Jetson's `nvvidconv` makes full-range YUV that decoders read as limited range, clipping the bright sky and skyline.
- **Candidate finder** (`finder.py`): Lab colour or darkness standing out from a 21 px local median, inside the water area. It leaves out what stood out in the previous sample before joining pixels into blobs (so a kite touching the far shore, the breakwater, masts or palm fronds stays a blob of its own), needs ≥ 4 px, and marks recurring spots busy. The labeller runs it on each new sample and keeps 64×64 crops (now and a minute earlier) in `data/candidates/`, with labels in `data/kitecam.db`. It also adds up to 10 candidates per sample from the "changed" finder (below) that the model gives ≥ 0.3, marked "live" on their tiles.
- **Labels**: 0 not kite, 1 kite, 2 unsure (left out of training), 3 rider (a person on the water, usually the dark dot near a kite), 4 wing (a handheld wing or sail: wing foilers, windsurfers; a kite foiler's kite is a kite). Labels can be merged at training time but never split, so label finely. New kite days are worth far more than more boats.
- **Live detection** (`finder.LiveDetector`, run in `app.py`): about once a second, after the camera's exposure has settled, while the sun is above −2° (`sun.DAYLIGHT_ELEVATION`). A candidate needs score ≥ 1, area ≥ 3 px and a long side of 2–15 px (`finder.LIVE_MIN_*`, `LIVE_MAX_LONG`; longer blobs are shimmer along the far shore), up to 30 px left of x 1410, where the water is nearer and kites look bigger (`LIVE_NEAR`). What stood out 15 s earlier is left out before pixels are joined into blobs (`LIVE_SPLIT`), and a kite must be seen in 2 checks in a row. A sighting joins the track whose predicted spot (last position moved on at its recent speed, at most 15 px/s) is nearest, within 40 px plus 5 px for each second the track has been missing; a track ends after 8 s unseen (`finder.TRACK_*`), so a kite behind a palm for a few seconds keeps its track. Boxes show only while a track was seen in the last 2 checks. The model then scores each candidate's crop, and a track counts as a kite while its crops average P(kite) ≥ 0.5 (`finder.KITE_P`). Without a model file the rule alone decides.
- **Two finders** (`finder.LIVE_METHOD`): `"standout"` (live now) looks for what stands out from its surroundings. `"changed"` compares each pixel's detail with the range of detail nearby 15–18 s earlier, so the static skyline cancels out and white kites in front of it are found. With no kites out, `"changed"` still boxes the far-side skyline about twice a minute, which the model can't yet tell from white kites. Switch to it once `mise run replay` shows few false boxes on every recording.
- **Kites move**: masts on moored yachts sway in strong wind and can score as kites, but stay put. A track only gets a clip, or counts on the strip, in notifications and for Bora, if its centre ranged at least 10 px (`finder.MIN_MOVE_PX`). Live boxes don't wait for this.
- **Clips** (`data/clips/`): a GIF for each kite track with ≥ 4 hits and P(kite) ≥ 0.7 (`CLIP_MIN_P`, stricter than live boxes because a clip stays up for days). Up to 10 frames at one per second, played at 2×, ~100–250 KB. Deleted after 7 days; at most 1,000 kept.
- **Tracks** (`data/tracks.db`): every track seen in 2+ checks with its path (`[t, x, y, w, h, score, p]` per check), the `water.json` version it belongs to, its clip, and `kite_p` (the model's average). Tracks under 0.2 aren't logged (glare, palms, waves: ~98% of tracks). Tracks from 0.2 to 0.5 are what the model turned down, kept for checking it and left off the Tracks page.
- **Wind** (`data/wind.db`): the labeller polls a BOM state observations XML over anonymous FTP every 10 min in daylight (BOM's per-station pages refuse scripts). **Not shown publicly**: under BOM's terms, content without a stated CC BY licence is for personal use only, and this feed states none. The public page links to wind sites instead. If BOM permission is ever sought, mention the page's donation buttons.
- **Notifications** (`notify.py`, run by the labeller once a minute): one "Kiters on the water" push through ntfy per kiting session, not per kite. It needs 2 kite tracks within 15 min, each seen in 3+ checks with P(kite) ≥ 0.7, so a single kiter is enough. A session ends after 30 min without kites. "Getting busy" goes out when at least 2 more kites are out at once than last announced. At most one message every 15 min and 20 a day (ntfy.sh's free plan allows 250 a day per IP, and topics are public). The message links to the page and attaches the newest clip by URL; no station wind. State is in `data/ntfy.json`. On the Jetson, `python3 kitecam/notify.py` shows what it would do now; `--test <topic>` sends a sample.
- **Bora** (`bora.py`, run by the labeller once a minute): pushes the kite count to bora.au, which shows it on the spot's page while it's under 10 minutes old (`POST /api/cams/onlycams`, static bearer token). `counts.kite` is the most kite tracks out at once in the last 5 min, counted like the notifications. With no kites it's left out, so Bora shows just the cam link rather than "Nobody on the water". `visibility` is good, dark (after sunset), starting, or offline (the camera server isn't answering or checking). It also sends tracks, zones, areas, model and finder, which Bora stores but doesn't show yet. No station wind. On the Jetson, `python3 kitecam/bora.py` shows what it would send now; `--send` sends it once.

## Kite model

`/srv/kitecam/models/kite.onnx` (not in git): a small CNN on the 64×64 crop minus its median colour (`finder.prep`), run with `cv2.dnn` at ~4 ms per crop. A new model file is picked up live, without a restart.

It's trained on the laptop with `kitecam/train/train.py`. The mise tasks in `mise.toml` run from anywhere in the repo:

| Task | Does |
|---|---|
| `mise run setup` | installs the training packages into `.venv` (runs automatically) |
| `mise run sync` | copies labels and crops from the Jetson to `~/kitecam-data/`, outside the repo |
| `mise run check <day>` | trains without that day and shows how the model does on it |
| `mise run train` | trains on every labelled day |
| `mise run video <day> [HH]` | copies a day (or one hour) of the all-day video to `~/kitecam-data/video/` |
| `mise run replay [source…]` | replays the `data/recordings/` captures (the green public boxes burnt into them are painted out), or hours of the all-day video (`~/kitecam-data/video/<day>`, `--from`/`--to` HH:MM), through the live detector with other rule settings, or with two models (`--model` twice). `--sheets DIR --kites` saves pictures of the boxed tracks |
| `mise run deploy` | makes the trained model live (asks first; atomic, keeps `kite.prev.onnx`) |
| `mise run rollback` | goes back to the previous model |
| `mise run retrain` | sync, train, deploy |

The Jetson's address goes in an untracked `mise.local.toml` at the repo root (`KITECAM_HOST`, optional `KITECAM_SSH_OPTS`).

Compare live settings with `mise run replay` before changing them. Held out by day, the model still needs more kite days: trained on one day it can keep most of another day's kites or only half, depending on the day.

## Configuration

`kitecam/water.json` (in git, pixel coordinates only). Both services reload it when it changes; no restart needed.

- `polygon`: the search area. It follows the curved horizon with 10–25 px of sky (kites fly above the far shore), about 25 px more on the left for kites flying high on very windy days, and stays ~10 px clear of rooftops and the beach fence. On the left it starts just right of the pier's tip (the tip and its walkway were dropped: people, not kites). Left of the crenellated chimney it reaches down to just above the crenellations. On the right it continues past the chimneys: above the chimney tops to a solid block (x 1882), then under that block to x 2000, down to just above the near roof, with one more chimney cut out. A notch left of the crenellated chimney (x 1568–1622, up to y 1112) leaves out the flag on a pole in front of the water, which flaps like a far kite in a light breeze. The public view ends at that block (x 1880, the neighbour's balcony slab): kites further right count for tracks and notifications but get no public box or clip. It was marked by hand on `/area.jpg` (a 2× retina screenshot: 2 screenshot px per sensor px; the cyan zone lines at x 850 and 1410 give the offset).
- `valid_from`: time of the last camera move; older frames are ignored.
- `zones`: pier / middle / shore, left to right, by x position, for "how far upwind".
- `areas`: named regions that may overlap the zones; context, not identity. West beach is the far water where foilers ride: from mid-bay (x 1150) out past the chimneys (x 1890), from just above the sandbar (left out) to above the horizon. The kiddie pool is the locals' name for all the nearby water, the far left included (the pier, middle and shore zones are all kiddie pool; west beach is further out). It's marked `"rest": true`, meaning whatever water is in no other area, so it has no polygon of its own. A kite flies 20–30 m above its rider and shows higher in the frame, so a kiter in the kiddie pool often appears against west beach.

After moving the camera: redraw the area, set `valid_from`, and redo `CROP_H`/`CROP_W` and `PRIVATE` in `app.py`.

`/srv/kitecam/config.json` (on the Jetson only, never in git, because it names the spot):

| Key | What |
|---|---|
| `wind` | feed URL, station WMO id, name |
| `location` | lat/lon for sunrise and sunset |
| `links` | public footer links: label + URL |
| `ntfy` | `topic`, `url` of the public page, optional `server`; without it, no notifications |
| `bora` | `token`, `spot`, optional `url`; without them, nothing goes to Bora |

## Deploy and test

1. Commit on the laptop with the GitHub noreply address (`git -c user.email=<id>+<user>@users.noreply.github.com commit ...`; GitHub rejects a private one), then push.
2. On the Jetson: `git fetch -q https://github.com/<owner>/<repo>.git +main:refs/remotes/origin/main && git merge --ff-only origin/main`.
3. `sudo systemctl restart onlycams-server` and/or `kitecam-labeler`. After a camera-server restart, detection resumes after ~75–90 s.
4. Test risky changes first on a copy under `/tmp` on the Jetson: import the module and use Flask's test client (`environ_base={"REMOTE_ADDR": ...}`; add the `CF-Connecting-IP` header to act as a visitor from the internet), or replay `data/recordings/` through the finder. Clean up `/tmp` afterwards.

## Operations, security, privacy

- Ports 22, 5000 and 5001 listen on the LAN only; the only path from the internet is the tunnel. Confirm the router has no port forwards.
- cloudflared comes from Cloudflare's apt repo, so `apt upgrade` updates it (the unit keeps `--no-autoupdate`). A rollback binary is at `/usr/local/lib/cloudflared-2024.2.0`.
- Ubuntu 18.04 is past standard support. Ubuntu Pro (free for personal use) would add ESM security updates; it isn't attached yet.
- The camera server uses ~30% of one core with detection running.
- Labels are the valuable data: back up `data/kitecam.db` and `data/candidates/` off the Jetson.
- Privacy: the public crop stops above a neighbour's rooftop terrace and at the neighbour's balcony slab on the right (x 1880). Right of the chimneys, below the roofline, the public view is blurred (`PRIVATE` in `app.py`). Kites and riders are a few pixels, so nobody is identifiable. Clips are deleted after 7 days. Training frames, labels, tracks and wind stay on the Jetson. Recognising friends by kite colour would publish when they're at the beach, so keep that LAN-only or ask them.

## Working agreements

- Don't break the public page; make changes additive.
- Don't upgrade the OS or JetPack, or replace the system Python.
- Ask before long or risky operations (reflashing, deleting files, large downloads) and before `sudo` beyond the routine service restarts above.
- Never edit code directly on the Jetson; deploy as above.
- Keep this file current after significant changes.

## Next steps

1. Keep labelling on different days, light and wind, including wings.
2. After each windy day: label its kites, `mise run sync`, `mise run check <that day>` to see how the model does on a day it hasn't seen, then `mise run retrain`. Check the turned-down tracks (`kite_p` < 0.5) for real kites.
3. A longer lens is the biggest possible recall gain. The mount is M12; a 4 mm, 8 MP lens with a 650 nm IR-cut filter (such as the WGWK-6330-A1) would make kites about 2.5× bigger. A second camera on CAM1 is the alternative. After a lens swap, redo everything in pixels (water area, zones, areas, crop, detector sizes) and relabel a few hundred kites; the old model helps sort them.
4. Use the idle GPU: run the kite model over the whole water strip on every check, not only on the finder's crops. Run as one convolution it's ~3 GFLOP a pass, tens of ms on the GPU; TensorRT 7.1.3 and `trtexec` are installed, pycuda isn't. It needs retraining with open water as not-kite, bigger shifts, the earlier frame as input (for masts and palms), and rounds of adding what it fires on. Test it on the all-day video against the live finder first.
5. Spot conditions: 10-minute measurements (kites per zone, share in areas, sideways speed, jumps) feed rules that show a status with its evidence, plus "what's it like now" buttons on `/preview`. Tune against the feedback and station wind, then make it public (without BOM data unless permitted). Check jumps on a recording first (maybe 2 Hz tracking). What the spot's regulars know:
   - kites slow and staying on the right (shore zone) = launching or waiting for wind;
   - riding the middle or reaching the pier = freeriding;
   - big jumps = strong wind (but non-jumpers freeride in strong wind too);
   - foilers and learners use west beach and get going in lighter wind.
6. Optional: BOM permission to show wind publicly; Ubuntu Pro; the Jetson pushing to Cloudflare R2 so nothing inbound reaches it.
