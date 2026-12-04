#!/usr/bin/python3

import cv2
import ipaddress
import os
import time
import datetime
import signal
import sys
import threading
import traceback
import pdb
import numpy as np
from flask import Response, Flask, abort, jsonify, redirect, render_template, request, send_from_directory

# The kite finder lives in ../kitecam, shared with the labelling service.
KITECAM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kitecam")
sys.path.insert(0, KITECAM_DIR)
import finder

# Latest frame as JPEG bytes, encoded once and shared by every viewer.
# frame_id goes up on each new camera frame, so each viewer is sent a frame
# exactly once instead of re-sending the same one in a tight loop.
latest_jpeg = None
frame_id = 0
frame_ready = threading.Condition()

# Set on SIGTERM/SIGINT so the capture loop can release the camera.
stop_requested = threading.Event()

# How long browsers and Cloudflare may cache /latest.jpg. The /live page
# refreshes on the same interval.
SNAPSHOT_MAX_AGE_S = 5

global last_minute 
last_minute = datetime.datetime.now().minute

# GStreamer Pipeline to access the Raspberry Pi camera
# Full sensor (mode 0) at ~2 fps: small, distant kites need every pixel, and
# a low frame rate keeps the CPU colour conversion of 8 MP frames cheap.
# flip 0 = no rotation; the camera is mounted upright on the balcony.
CAPTURE_W, CAPTURE_H = 3264, 2464
flip=0
GSTREAMER_PIPELINE = ('nvarguscamerasrc sensor-mode=0 ! video/x-raw(memory:NVMM), width=%d, height=%d, format=(string)NV12, framerate=2/1 ! nvvidconv flip-method=%d ! video/x-raw, format=(string)BGRx ! videoconvert ! video/x-raw, format=(string)BGR ! appsink wait-on-eos=false max-buffers=1 drop=True'
    % (CAPTURE_W, CAPTURE_H, flip))

# Public view in full-sensor pixels (1230x365): the bay as seen through the
# window, from just left of the pier's end to the chimney on the right. The
# bottom stops above the neighbour's rooftop terrace (people sit there); the
# extra sky at the top keeps the text overlays off the water.
# Redo after moving the camera.
CROP_H = slice(960, 1325)
CROP_W = slice(520, 1750)

# Clean full-sensor frames (no overlays) for testing kite detection. They stay
# on the Jetson: not public and not in git. ~1 MB each, so ~1 GB per day.
SAMPLES_DIR = os.environ.get("KITECAM_SAMPLES_DIR", "/srv/kitecam/samples")
SAMPLE_INTERVAL_S = 60

# Live kite detection on the raw frame, about once a second. Confirmed kites
# get a box in the public view (PUBLIC_KITE_BOXES); the LAN-only /preview
# page also shows the maybes and the search area.
LIVE_CHECK_S = 1.0
PUBLIC_KITE_BOXES = True
# Auto-exposure takes about a minute to settle after the camera starts.
# Comparing against a washed-out frame from then makes everything look new.
LIVE_SETTLE_S = 60
WATER_PATH = os.path.join(KITECAM_DIR, "water.json")
latest_raw = None    # newest full-sensor frame, read by the detector
latest_view = None   # newest public view (cropped, with text), before JPEG
camera_started = None
live_state = {"ready": False, "checked": 0.0, "kites": [], "maybe": [], "area": None}

# Create the Flask object for the application
app = Flask(__name__)

def captureFrames():
    global latest_raw, latest_view, camera_started
    # Video capturing from OpenCV
    video_capture = cv2.VideoCapture(GSTREAMER_PIPELINE, cv2.CAP_GSTREAMER)

    # First sample after one interval: frames are washed out for about a
    # minute after start while auto-exposure settles.
    last_sample = time.time()
    while video_capture.isOpened() and not stop_requested.is_set():
        return_key, raw = video_capture.read()
        if not return_key:
            break
        if camera_started is None:
            camera_started = time.time()
        latest_raw = raw

        if time.time() - last_sample >= SAMPLE_INTERVAL_S:
            save_sample(raw)
            last_sample = time.time()

        frame = crop(raw)
        watermark(frame)
        latest_view = frame
        state = live_state
        # Boxes only while detection is running, so a stalled detector never
        # leaves a stale box behind. Samples above stay box-free.
        if PUBLIC_KITE_BOXES and state["kites"] and time.time() - state["checked"] < 5:
            frame = frame.copy()
            draw_kites(frame, state["kites"])
        save_to_disk(frame)
        publish_frame(frame)

        key = cv2.waitKey(30) & 0xff
        if key == 27:
            break

    video_capture.release()
    print("camera released", flush=True)


def detectKites():
    global live_state
    detector = finder.LiveDetector(WATER_PATH)
    while not stop_requested.wait(LIVE_CHECK_S):
        raw = latest_raw
        if raw is None or time.time() - camera_started < LIVE_SETTLE_S:
            continue
        try:
            ready = detector.update(raw, time.time())
            live_state = {"ready": ready, "checked": time.time(), "kites": detector.kites(),
                          "maybe": detector.maybe(), "area": detector.water.polygon}
        except Exception:
            traceback.print_exc()
            stop_requested.wait(60)  # retry, without flooding the log

# Detector results are in full-sensor pixels; the view starts at the crop.
def draw_kites(view, kites):
    ox, oy, pad = CROP_W.start, CROP_H.start, 10
    for k in kites:
        x, y = int(k["x"]) - ox, int(k["y"]) - oy
        cv2.rectangle(view, (x - pad, y - pad), (x + k["w"] + pad, y + k["h"] + pad), (0, 255, 0), 2)
        cv2.putText(view, "kite", (x - pad, y - pad - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

def draw_live(view, state):
    # Preview extras: the search area and the maybes, then the kites.
    ox, oy, pad = CROP_W.start, CROP_H.start, 10
    if state["area"] is not None:
        cv2.polylines(view, [(state["area"] - [ox, oy]).astype(np.int32)], True, (60, 60, 255), 1)
    for k in state["maybe"]:
        x, y = int(k["x"]) - ox, int(k["y"]) - oy
        cv2.rectangle(view, (x - pad, y - pad), (x + k["w"] + pad, y + k["h"] + pad), (0, 215, 255), 1)
    draw_kites(view, state["kites"])

def crop(frame):
    # Copy so the text drawn on the public view never touches the raw frame.
    return frame[CROP_H, CROP_W].copy()

def save_sample(raw):
    now = datetime.datetime.now()
    day_dir = os.path.join(SAMPLES_DIR, now.strftime("%Y-%m-%d"))
    try:
        os.makedirs(day_dir, exist_ok=True)
    except OSError as e:
        print("sample not saved: %s" % e, flush=True)
        return
    cv2.imwrite(os.path.join(day_dir, now.strftime("%H%M%S.jpg")), raw,
                [cv2.IMWRITE_JPEG_QUALITY, 90])

def save_to_disk(frame):
    global last_minute
    if datetime.datetime.now().minute != last_minute:
        cv2.imwrite('/home/anton/Desktop/test.jpg', frame)
        print("saved")
        last_minute=datetime.datetime.now().minute

def watermark(frame):
    fnt=cv2.FONT_HERSHEY_DUPLEX
    frame=cv2.putText(frame, datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), (30,50),fnt,1.5,(112,0,255),2)
    frame=cv2.putText(frame, "powered by friendlyantz", (30, 100),fnt,1.0,(112,0,55),1)

    # PayID bar in the bottom-right corner, over the buildings: on the left
    # the water reaches the bottom of the view.
    text = "buy CEO a beer --> PayID: friendlyantz@up.me"
    (text_w, _), _ = cv2.getTextSize(text, fnt, 1.0, 2)
    h, w = frame.shape[:2]
    x = w - 20 - text_w
    frame=cv2.rectangle(frame,(x - 10, h - 10),(w - 10, h - 50),(175,175,175),-1)
    frame=cv2.putText(frame, text, (x, h - 20),fnt,1.0,(255,127,0),2)

def blur(frame):
    # BLUR
    height, width = frame.shape[:2]
    start_x = int(0.55 * width)
    end_x = width
    start_y = int(0.65 * height)
    end_y = height
    region_to_blur = frame[start_y:end_y, start_x:end_x]
    blurred_region = cv2.GaussianBlur(region_to_blur, (25, 25), 0)

    frame[start_y:end_y, start_x:end_x] = blurred_region

    # BLUR
    height, width = frame.shape[:2]
    start_x = int(0.75 * width)  
    end_x = width
    start_y = int(0.00 * height)
    end_y = height
    region_to_blur = frame[start_y:end_y, start_x:end_x]
    blurred_region = cv2.GaussianBlur(region_to_blur, (25, 25), 0)
    frame[start_y:end_y, start_x:end_x] = blurred_region

def publish_frame(frame):
    global latest_jpeg, frame_id
    # Quality 85 looks the same as the default 95 at about half the bytes.
    ok, encoded_image = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return
    with frame_ready:
        latest_jpeg = encoded_image.tobytes()
        frame_id += 1
        frame_ready.notify_all()

def encodeFrame():
    last_sent = 0
    while True:
        # Block until the camera has produced a frame this viewer hasn't had.
        with frame_ready:
            frame_ready.wait_for(lambda: frame_id != last_sent, timeout=10)
            if frame_id == last_sent:
                continue
            last_sent = frame_id
            jpeg = latest_jpeg

        yield(b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' +
            jpeg + b'\r\n')

def from_lan():
    # Visitors from the internet arrive through the Cloudflare tunnel, and
    # Cloudflare adds CF-Connecting-IP to every such request (visitors can't
    # remove it). Requests on the home network come straight from a private
    # address without it.
    if "CF-Connecting-IP" in request.headers:
        return False
    try:
        return ipaddress.ip_address(request.remote_addr).is_private
    except ValueError:
        return False

def send_to_live():
    response = redirect("/live")
    # Keep the Location relative. Werkzeug 2.0 makes it absolute from the
    # request, which says http:// behind the tunnel and costs visitors an
    # extra redirect to https.
    response.autocorrect_location_header = False
    return response

# LAN only. Every viewer gets their own copy of every frame (1-2 Mbit/s),
# which Cloudflare can't cache, so outside viewers would use up the home
# upload. Visitors from outside go to the cached /live page instead.
@app.route("/stream")
def streamFrames():
    if not from_lan():
        return send_to_live()
    return Response(encodeFrame(), mimetype = "multipart/x-mixed-replace; boundary=frame")

# Latest frame as a cacheable JPEG. Cloudflare keeps a copy for
# SNAPSHOT_MAX_AGE_S, so the home connection serves it about once per
# interval no matter how many people are watching.
@app.route("/latest.jpg")
def latest_snapshot():
    with frame_ready:
        jpeg = latest_jpeg
    if jpeg is None:
        return Response("camera starting", status=503,
            headers={"Retry-After": str(SNAPSHOT_MAX_AGE_S), "Cache-Control": "no-store"})
    return Response(jpeg, mimetype="image/jpeg",
        headers={"Cache-Control": "public, max-age=%d" % SNAPSHOT_MAX_AGE_S})

# The homepage is the live page: Cloudflare serves its images from cache,
# while the old homepage (a 200 KB still) came from the home connection on
# every visit.
@app.route("/")
@app.route("/live")
def live():
    # Same interval number the page's script uses, so even the first image
    # is a shared URL. A bare /latest.jpg would sit in browser caches for
    # hours, because Cloudflare raises the browser max-age to 4 h.
    bucket = int(time.time() // SNAPSHOT_MAX_AGE_S)
    return render_template("live.html", interval_s=SNAPSHOT_MAX_AGE_S, bucket=bucket)

# LAN only while kite detection is being tuned: the public view with boxes
# around detected kites, about once a second.
@app.route("/preview")
def preview():
    if not from_lan():
        return send_to_live()
    return render_template("preview.html", check_s=LIVE_CHECK_S)

@app.route("/preview.jpg")
def preview_image():
    if not from_lan():
        abort(403)
    view, state = latest_view, live_state
    if view is None:
        abort(503)
    view = view.copy()
    draw_live(view, state)
    ok, jpeg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return Response(jpeg.tobytes(), mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

@app.route("/preview.json")
def preview_status():
    if not from_lan():
        abort(403)
    state = live_state
    response = jsonify(ready=state["ready"], kites=state["kites"], maybe=state["maybe"],
        checked_s_ago=round(time.time() - state["checked"], 1) if state["checked"] else None)
    response.headers["Cache-Control"] = "no-store"
    return response

PICTURE_DIRECTORY = '/home/anton/Desktop'

@app.route('/test')
def test():
    return render_template('test.html', picture_files=['test.jpg'])

@app.route('/pictures/<filename>')
def render_picture(filename):
    return send_from_directory(PICTURE_DIRECTORY , filename)

# check to see if this is the main thread of execution
if __name__ == '__main__':

    # Create a thread and attach the method that captures the image frames, to it
    process_thread = threading.Thread(target=captureFrames)
    process_thread.daemon = True

    # Start the thread
    process_thread.start()

    # Kite detection reads the newest frame on its own schedule, so a slow
    # check never holds up the camera or the public view.
    threading.Thread(target=detectKites, daemon=True).start()

    # systemctl stop (also the 21:00 cron) sends SIGTERM. Let the capture
    # thread release the camera first: if the process dies holding it,
    # nvargus-daemon can get stuck and the next start fails with
    # "Failed to create CameraProvider".
    def shutdown(signum, _frame):
        stop_requested.set()
        process_thread.join(timeout=5)
        sys.exit(0)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    # start the Flask Web Application
    # While it can be run on any feasible IP, IP = 0.0.0.0 renders the web app on
    # the host machine's localhost and is discoverable by other machines on the same network 
    app.run(
            "0.0.0.0", 
            port="5000",
            # debug=True
            )
