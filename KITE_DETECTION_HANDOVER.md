# Handover: kite detection on the Jetson Nano weather cam

> For Claude Code: what is built, how it runs, how to change it. The git repo on the laptop is the source of truth; the Jetson has a checkout of the same repo and only gets code by fast-forwarding to what was pushed (§8). **The repo is public: never commit the spot's location, station names or IDs, LAN addresses or secrets.**

## 1. Goal

A public weather-cam page for a kite spot that shows the live view, boxes around kites, clips of recent kiters, and (in progress) a spot-conditions status worked out from what the kiters are doing. Later: kite counts over time and alerts.

## 2. Platform

| Item | Fact |
|---|---|
| Board | Original Jetson Nano B01 (4 GB). JetPack 4.4.1 = L4T R32.4.4: CUDA 10.2, cuDNN 8.0, TensorRT 7.1.3. Ubuntu 18.04.6, Python 3.6.9, Flask 2.0.3, OpenCV 4.1.1 (NVIDIA build with GStreamer), Pillow 5.1. |
| Camera | IMX219 (Pi Camera v2 type) with a ~160° fisheye lens on CAM0; CAM1 free. Full sensor 3264×2464 via GStreamer `nvarguscamerasrc` at ~2 fps. Indoors behind a window since 2026-12-04 (lens close to the glass). |
| Kite size | ~6–9 px on the fisheye, so stock detectors (COCO/YOLO "kite") are useless and we train on our own labels. A zoom lens or a second camera on CAM1 is the biggest possible recall gain. |
| Storage | 200 GB card (2018), ~154 GB free. |
| Power | ~1.8 W normal, ~5 W with all cores busy; the micro-USB supply holds 4.94 V under full load. |
| Access | SSH key-only as the app user (passwordless sudo). Remote login shell is zsh: keep one-liners POSIX or pipe scripts to `bash -s`. git 2.17, no GitHub SSH key (pulls over HTTPS). Docker is installed but unused. |

Gotchas:
- If the camera process is killed while holding the camera, `nvargus-daemon` gets stuck ("Failed to create CameraProvider"). `app.py` releases the camera on SIGTERM; recovery: stop the server, `sudo systemctl restart nvargus-daemon`, start it.
- Pink cast, strongest at the edges: the ISP tuning is for the stock lens.
- Auto-exposure takes ~1 minute to settle after the camera starts.

## 3. Services

| Service | Code | Port | Reachable from | Does |
|---|---|---|---|---|
| `onlycams-server` (systemd) | `webcam/app.py` | 5000 | internet via the Cloudflare tunnel (allowlisted paths only, §4), and the LAN | owns the camera, which sleeps from dusk to first light (sun 6° below the horizon, `sun.CAMERA_ELEVATION`: about 21:10–05:15 in December, for early sessions) while the server and page stay up; public view (crop, text, PayID bar bottom-right, green boxes on confirmed kites); live detection; kite clips; track log; training samples |
| `kitecam-labeler` (systemd) | `kitecam/labeler.py` | 5001 | LAN only (not on the tunnel) | candidate finder on the samples; labelling page; Tracks page; wind poller; ntfy notifications; Bora push |
| `cloudflared` (systemd) | Cloudflare apt package | – | outbound only | tunnels the public hostname to `localhost:5000` |

The labeller's unit file is `kitecam/kitecam-labeler.service` (`Nice=10`). Restarting the labeller is always safe; it never touches the camera.

## 4. Public page and caching

Only these paths answer through the tunnel (`PUBLIC_PATHS` / `PUBLIC_CLIP` in `app.py`). `/stream` and `/preview` redirect outsiders to `/live`; everything else is 404 from outside, including any route added later unless it's listed.

| Path | Cache | Notes |
|---|---|---|
| `/`, `/live` | `max-age=30`, cached by a Cloudflare Cache Rule (host + path, edge TTL from the header, browser TTL respects origin) | the page; refreshes the image every 3 s with a crossfade; footer links come from config (§7) |
| `/latest.jpg?t=<3 s slot>` | `max-age=3` | every viewer asks for the same slot URL, so Cloudflare fetches one image per slot |
| `/kites/recent.js?t=<30 s slot>` | `max-age=30` | JSON list of the last 3 clips; `.js` because Cloudflare caches by extension and skips `.json` |
| `/kites/<day>/<HHMMSS_x>.gif` | `max-age=86400, immutable` | kite clips |

`off_slot()` redirects made-up `?t=` values or extra parameters to the current slot, so nobody can skip the cache. Tiered Cache is on. The Flask dev server handles ~200 uncached requests/s; with this caching, home upload stays ~0.3 Mbit/s whatever the number of viewers, and Cloudflare only fetches while someone is watching. Cloudflare's free plan forbids serving video or large files through the CDN, so the page uses JPEG snapshots and small GIF clips only.

## 5. LAN-only tools

| URL (Jetson's LAN address) | What |
|---|---|
| `:5000/stream` | full-rate MJPEG of the public view (focusing, testing) |
| `:5000/preview` | public view about once a second with green (confirmed) and yellow (maybe, or turned down by the model) boxes, each with the model's P(kite); search area, zones, areas, status and latest station wind |
| `:5000/tracks.json` | latest 50 tracks summarised |
| `:5001/` | labelling page: tap kite / rider / wing / unsure, Save = rest not kite; the crops the live model is least sure about come first (P nearest 0.5, shown on each crop; rescored after each deploy); review mode ("not kite", sorted by score); per-day "nobody kiting" button; **Show search area** (`/area.jpg`) |
| `:5001/add` | add a kite the finder missed (white kites against the far shore, mostly): click it on a recent sample at full size (zoom, step back a minute at a time), pick kite / rider / wing / unsure, save. Saved like a labelled candidate (`added` = 1, a nominal 4×4 box); a click within 6 px of a finder candidate relabels that one instead |
| `:5001/tracks` | Tracks page: day map of tracks coloured by station wind, kites per 10 min stacked by zone, wind chart on the same time axis, tables |

## 6. Data pipeline (files under `/srv/kitecam/`)

- **Samples** (`samples/YYYY-MM-DD/`): once a minute in daylight, a band around the water area (`HHMMSS_band_X_Y.jpg`, ~160 KB, on the 16 px JPEG grid) plus one full frame an hour. ~150 MB/day. `finder.load_frame()` puts a band back on a full-size black frame, so coordinates stay full-frame.
- **Candidate finder** (`kitecam/finder.py`): Lab colour or darkness standing out from a 21 px local median, inside the water polygon; drops what stood out at the same spot in the previous sample; ≥ 4 px; marks recurring spots busy. The labeller runs it once a minute and keeps 64×64 crops (now and a minute earlier) in `data/candidates/`, labels in `data/kitecam.db`.
- **Labels**: 0 not kite, 1 kite, 2 unsure (left out of training), 3 rider (person on the water, usually the dark dot near a kite), 4 wing (handheld wing or sail at the rider: wing foilers, windsurfers; a kite foiler's kite is a kite). Labels can be merged at training time but never split, so label finely. As of 2026-12-06: 384 kite (4 and 5 Dec), 182 rider, 5,958 not kite (including two light-wind days of sailing-school dinghies and their pilot boat), 150 unsure, 0 wing. New kite days are worth far more than more boats.
- **Live detection** (`finder.LiveDetector`, run in `app.py`): about once a second, after the 60 s exposure settle, paused when the sun is below −2° (`kitecam/sun.py`). A candidate needs score ≥ 2, area ≥ 4 px and a long side of 3-15 px (`finder.LIVE_MIN_*`, `LIVE_MAX_LONG`), new compared with 15 s earlier, seen in 2 checks in a row. First tuned (5 / 10 / 5) by replaying a 4-minute recording (`data/recordings/`): all 17 tracks were kites, boxed 32% of the time. Loosened to 4 / 6 / 4 on 2026-12-06 once the model filtered: kites boxed 51% of the replay instead of 45%, two more faint kites, and the boat recording gained only a box lasting a second or two; score 3 boxed a blob on the sandbar 5% of the time. Loosened again that evening to 2 / 4 / 3-15 for far-side kites, mostly white ones against the far shore whose dark edges score 3-4: on a 4-minute recording of them (`2026-12-06_1642_kites_glare`) kites were boxed 11% of the time instead of 1%, 4 Dec 53%, boats 3% (no clips); without the 15 px cap shimmer along the far shore was boxed. That still missed white kites against the far shore's skyline (of 24 added by hand, none found: merged with the buildings or "was there"). Since the same evening the live finder is **what changed** (`finder.LIVE_METHOD = "changed"`, `changed_candidates`): each pixel's detail (LAB minus the local median) now against the range of detail nearby 15-18 s earlier, so the static skyline cancels out and darker, brighter or coloured kites in front of it don't; a blob must also stand out now. Replays: 4 Dec 84% boxed (from 50%), white-kite recording 44% (from 6%), but palm fronds, moored yachts and dark bits by dinghy sails boxed 33% of the boat recording until the model learns them; ~380 ms and ~23 crops per check on the Jetson. The user chose to go live and train the false boxes away: the labelling sampler also adds the changed finder's candidates the model gives ≥ 0.3 (up to 10 per sample, marked "live" on their tiles). Switched back to `LIVE_METHOD = "standout"` at 18:31 the same evening: with no kites out, the changed finder boxed ~2 things a minute on the far-side skyline (P 0.55-0.99, a false public clip every minute or two), which the model, taught white kites there, can't yet tell apart. The labelling sampler still adds the changed finder's likely kites ("live" tiles), so training continues; switch back once `mise run replay` shows few false boxes on all three recordings. Compare settings with `mise run replay` (`kitecam/train/replay.py`) before changing them; both recordings have green public boxes burnt in, which it paints out. Since 2026-12-06 the **kite model** (below) also scores each strong candidate's crop, and a track counts as a kite only while its crops average P(kite) ≥ 0.5 (`finder.KITE_P`); without a model file the rule alone decides. Kite boxes are labelled with the model's confidence ("kite 97%", capped at 99%) on the public view too; turned-down tracks show only on `/preview`.
- **Kite model** (`/srv/kitecam/models/kite.onnx`, not in git): a small CNN on the 64×64 crop minus its median colour (`finder.prep`), run with `cv2.dnn` (~4 ms per crop). Trained on the laptop with `kitecam/train/train.py`; mise tasks (`mise.toml` at the repo root, run from anywhere in the repo) do the rest: `mise run setup` (packages into `.venv`, automatic), `sync` (labels and crops to `~/kitecam-data/`, outside the repo), `check <day>`, `train`, `deploy` (asks first; atomic, keeps `kite.prev.onnx`), `rollback`, and `retrain` (sync + train + deploy). The Jetson's address goes in an untracked `mise.local.toml` at the repo root (`KITECAM_HOST`, optional `KITECAM_SSH_OPTS`). A new model file is picked up live, no restart. Held out by day, on what the rule boxes: trained on 4 Dec's 316 kites it kept 15/15 of 5 Dec's kites and let ~10% of false boxes through; trained on 5 Dec's 68 kites it kept only ~47% of 4 Dec's, so it needs more kite days. Replays: 4 Dec kites 15 of 16 tracks kept, same 7 clips; 6 Dec dinghies 22 tracks and 8 clips → 1 track, 0 clips (both days were in training, so optimistic).
- **Clips** (`data/clips/`): a GIF for each kite track with ≥ 4 hits and the model at least 0.7 sure (`CLIP_MIN_P`, stricter than live boxes since a clip stays up for days) (≤ 10 frames at one per second, played at 2×, 63 colours plus a reserved green marker), ~100–250 KB, deleted after 7 days (at most 1,000 kept). The newest 3 show as "Recent kiters", with a date once older than a day. Overnight the page shows the last daylight picture, dimmed, with "Camera sleeping until <first light>", and the clips stay up.
- **Tracks** (`data/tracks.db`): every track seen in 2+ checks with its path (`[t, x, y, w, h, score, p]` per check), the `water.json` version it belongs to, its clip, and `kite_p` (the model's average; NULL from before the model). Tracks under 0.5 are what the model turned down: kept for checking it, left off the Tracks page. All rule-only tracks from before the model (4 Dec to 6 Dec 11:59, about 2,400, mostly sailing-school boats) were deleted, so every track has a model score; a copy with them is on the laptop.
- **Wind** (`data/wind.db`): the labeller polls a BOM state observations XML over anonymous FTP every 10 min in daylight (BOM's per-station web pages refuse scripts). **Not shown publicly**: under BOM's terms, content without a stated CC BY licence is personal use only ("must not supply it to any other person"), and this feed states none. The public page links to wind sites instead. If BOM permission is ever sought, mention the page's donation buttons.
- **Notifications** (`kitecam/notify.py`, run by the labeller once a minute): a "Kiters on the water" push through ntfy per kiting session, not per kite. It needs 2 kite tracks within 15 min, each seen in 3+ checks with the model at least 0.7 sure (stricter than the public boxes' 0.5, since so few tracks trigger it), so a single kiter is enough; a session ends after 30 min without kites; during a session, "Getting busy" goes out when at least 2 more kites are out at once than last announced; at most one message every 15 min and 20 a day. ntfy.sh's free plan allows 250 messages a day per home IP, and topics are public. The message links to the page and attaches the newest clip by URL (fetched from Cloudflare's cache, not ntfy's attachment allowance); no station wind (BOM terms). State in `data/ntfy.json`. On the Jetson, `python3 kitecam/notify.py` shows what it would do now; `--test <topic>` sends a sample.
- **Bora** (`kitecam/bora.py`, run by the labeller once a minute): pushes how many kites are out to Bora (bora.au, a friend's wind map), which shows it on its page for the spot while it's under 10 minutes old (`POST /api/cams/onlycams`, a static bearer token). `counts.kite` is the most kite tracks out at once in the last 5 min, by the notifications' bar; with no kites it's left out, so Bora shows just the cam link rather than claiming "Nobody on the water". `visibility` is good, dark (after sunset), starting, or offline (the camera server isn't answering or checking). Extras Bora stores as sent but doesn't show yet: tracks, zones, areas, model, finder. No station wind. On the Jetson, `python3 kitecam/bora.py` shows what it would send now; `--send` sends it once.

## 7. Configuration

- `kitecam/water.json` (in git, pixel coordinates only):
  - `polygon`: the search area. It follows the curved horizon with 10–25 px of sky (kites fly above the far shore), about 25 px more on the left for kites flying high on very windy days and stays ~10 px clear of rooftops and the beach fence. On the left it starts just right of the pier's tip (the tip and its walkway, people not kites, were dropped). Left of the crenellated chimney it reaches down to just above the crenellations. On the right it continues past the chimneys: above the chimney tops to a solid block (x 1882), then under that block to x 2000, down to just above the near roof, with one more chimney cut out. The public view ends at that block (x 1880, the neighbour's balcony slab), so only the part under the block right of it is outside the view: kites there count for tracks and notifications but get no public box or clip. All of this was marked by the user on `/area.jpg` (a 2× retina screenshot: 2 screenshot px per sensor px, the cyan zone lines at x 850 and 1410 give the offset).
  - `valid_from`: time of the last camera move; older frames are ignored.
  - `zones`: pier / middle / shore (left to right) by x position, for "how far upwind".
  - `areas`: named regions that may overlap zones. They're context, not identity. West beach, drawn by the user, is the far water where foilers ride: from mid-bay (x 1150) out past the chimneys (x 1890), from just above the sandbar (left out) to above the horizon. The kiddie pool is the water inside the sandbar, across all three zones; it's marked `"rest": true`, meaning whatever water is in no other area, so it has no polygon of its own. A kite flies 20–30 m above its rider and shows higher in the frame, so a kiter in the kiddie pool often appears against west beach: areas are rough context, not where someone rides.

  Both services reload it on change; no restart needed. After moving the camera, redraw it, set `valid_from`, and redo `CROP_H`/`CROP_W` in `app.py`.
- `/srv/kitecam/config.json` (on the Jetson only, never in git, because it names the spot): `wind` (feed URL, station WMO id, name), `location` (lat/lon for sunrise and sunset), `links` (public footer links: label + URL), `ntfy` (`topic`, `url` of the public page, optional `server`; without it no notifications), `bora` (`token`, `spot`, optional `url`; without them nothing goes to Bora).

## 8. Deploy and test

1. Commit on the laptop with the GitHub noreply address (`git -c user.email=<id>+<user>@users.noreply.github.com commit ...`; GitHub rejects the private one), then push.
2. On the Jetson: `git fetch -q https://github.com/<owner>/<repo>.git +main:refs/remotes/origin/main && git merge --ff-only origin/main`.
3. `sudo systemctl restart onlycams-server` and/or `kitecam-labeler`. After a camera-server restart, detection resumes after ~75–90 s.
4. Test risky changes first on a copy under `/tmp` on the Jetson: import the module and use Flask's test client (`environ_base={"REMOTE_ADDR": ...}`; add the `CF-Connecting-IP` header to simulate tunnel traffic), or replay `data/recordings/` through the finder. Clean up `/tmp` afterwards.

## 9. Operations, security, privacy

- Ports 22/5000/5001 listen on the LAN only; the only internet path is the tunnel (confirm the router has no port forwards).
- cloudflared comes from Cloudflare's apt repo, so `apt upgrade` updates it (the unit keeps `--no-autoupdate`). A rollback binary is at `/usr/local/lib/cloudflared-2024.2.0`.
- Ubuntu 18.04 is past standard support. Ubuntu Pro (free for personal use) would add ESM security updates; it isn't attached yet.
- The camera server uses ~30% of one core with detection; the board ~10% CPU overall.
- Labels are the valuable data: back up `data/kitecam.db` and `data/candidates/` off the Jetson.
- Privacy: the public crop stops above a neighbour's rooftop terrace and at the neighbour's balcony slab on the right (x 1880); right of the chimneys, below the roofline, the public view is blurred (`PRIVATE` in `app.py`: terrace heaters and building); kites and riders are a few pixels, so nobody is identifiable; clips are deleted after 7 days; training frames, labels, tracks and wind stay on the Jetson. Recognising friends by kite colour (a later idea) would publish when they're at the beach, so keep it LAN-only or ask them.

## 10. Working agreements

- Don't break the public page; make changes additive.
- Don't upgrade the OS or JetPack, or replace system Python.
- Ask before long or risky operations (reflashing, deleting the user's files, large downloads) and before `sudo` beyond the routine service restarts in §8.
- Never edit code directly on the Jetson; deploy as in §8.
- Keep this file current after significant changes.

## 11. Next steps

1. Keep labelling on different days, light and wind (including wings).
2. Kite model v1 is live (§6). After the next windy day: label its kites, `mise run sync`, then `mise run check <that day>` to see how it does on a day it hasn't seen, then `mise run retrain`; also check the turned-down tracks (`kite_p` < 0.5) for real kites. A longer lens is still the biggest possible gain (the mount is M12; a 4 mm, 8 MP lens with a 650 nm IR-cut filter, such as the WGWK-6330-A1, would make kites about 2.5× bigger), but the order was cancelled on 2026-12-06. If it's ever swapped: redo everything in pixels (water area, zones, areas, crop, detector sizes) and relabel a few hundred kites; the old model helps sort them.
3. Spot conditions: 10-minute measurements (kites per zone, share in areas, sideways speed, jumps) feed rules that show a status with its evidence, plus "what's it like now" feedback buttons on `/preview`. Tune against the feedback and station wind, then make it public, without BOM data unless permitted. Check jumps on a recording first (maybe 2 Hz tracking). The user's knowledge of the spot:
   - kites slow and staying on the right (shore zone) = launching or waiting for wind;
   - riding the middle or reaching the pier = freeriding;
   - big jumps = strong wind (but non-jumpers freeride in strong wind too);
   - foilers and learners use west beach and get going in lighter wind.
4. Optional: BOM permission to show wind publicly; Ubuntu Pro; a zoom lens or second camera; the Jetson pushing to Cloudflare R2 so nothing inbound reaches it.
