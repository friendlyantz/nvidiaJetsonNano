#!/usr/bin/python3

import cv2
import time
import datetime
import signal
import sys
import threading
import pdb
from flask import Response, Flask, render_template, send_from_directory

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
# 0 = no rotation. The camera is now mounted upright on the balcony; it used
# to be upside down, hence the old flip=2 (rotate 180).
flip=0
dispW=1440
dispH=1080
# dispW=960
# dispH=616
# Same view as the old rows 300-750 / cols 0-1000 crop at flip=2,
# mapped through the 180 degree turn.
CROP_H = slice(330, 780)
CROP_W = slice(440, 1440)
GSTREAMER_PIPELINE = 'nvarguscamerasrc ! video/x-raw(memory:NVMM), width=1920, height=1080, format=(string)NV12, framerate=1/1 ! nvvidconv flip-method='+str(flip)+' ! video/x-raw, width='+str(dispW)+', height='+str(dispH)+', format=(string)BGRx ! videoconvert ! video/x-raw, format=(string)BGR ! appsink wait-on-eos=false max-buffers=1 drop=True'

# Create the Flask object for the application
app = Flask(__name__)

def captureFrames():
    # Video capturing from OpenCV
    video_capture = cv2.VideoCapture(GSTREAMER_PIPELINE, cv2.CAP_GSTREAMER)

    posX=10
    posY=50
    dx=35
    dy=2
    while video_capture.isOpened() and not stop_requested.is_set():
        return_key, frame = video_capture.read()
        if not return_key:
            break

        frame = crop(frame)

        frame_w = len(frame[0])
        frame_h = len(frame)
        box_w = int(0.2*frame_w)
        box_h = int(0.2*frame_h)

        posX, dx = increment(posX, dx, box_w, frame_w)
        posY, dy = increment(posY, dy, box_h, frame_h)

        draw_rectangle(frame, posX, posY, box_w, box_h)

        frame = mask(frame)

        watermark(frame)
        save_to_disk(frame)
        publish_frame(frame)

        key = cv2.waitKey(30) & 0xff
        if key == 27:
            break

    video_capture.release()
    print("camera released", flush=True)


def mask(frame):
    frame_w = len(frame[0])
    frame_h = len(frame)
    # masking
    cvLogo=cv2.imread('/home/anton/Desktop/cv.jpg')
    cvLogo=cv2.resize(cvLogo, (frame_w,frame_h))
    cvLogoGray=cv2.cvtColor(cvLogo, cv2.COLOR_BGR2GRAY)

    # create masks
    #BG
    _,BGMask = cv2.threshold(cvLogoGray, 225, 255, cv2.THRESH_BINARY)
    background = cv2.bitwise_and(frame, frame, mask=BGMask)

    #FG
    blended = cv2.addWeighted(frame, 0.9, cvLogo, 0.1, 0)
    FGMask = cv2.bitwise_not(BGMask)
    foreground = cv2.bitwise_and(blended, blended, mask=FGMask)

    # add BG + FG
    return cv2.add(background, foreground)

def increment(posX, dx, box_w, frame_w):
    posX = posX + dx
    if posX+box_w>=frame_w or posX <= 0:
        dx=dx*(-1)
        posX = posX + dx + dx
    return posX, dx

def crop(frame):
    return frame[CROP_H, CROP_W] 

def draw_rectangle(frame, posX, posY, width, height):
    height_range = slice(posY,posY+height)
    width_range = slice(posX,posX+width)
    roi = frame[height_range, width_range].copy() # height, width
    roiGray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    roiGray = cv2.cvtColor(roiGray, cv2.COLOR_GRAY2BGR)
    bitwise_and = cv2.bitwise_and(frame[height_range, width_range], roiGray)
    bitwise_or = cv2.bitwise_or(frame[height_range, width_range], roiGray)
    bitwise_xor = cv2.bitwise_xor(frame[height_range, width_range], roiGray)
    frame[height_range, width_range]=bitwise_and
    frame = cv2.rectangle(frame, (posX, posY), (posX+width, posY+height), (0,0,255))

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

    # rectangual-circle frames,corner,corner/radius, BGR, thickness(-1 for fill shape)
    frame=cv2.rectangle(frame,(30, len(frame) - 10),(850,len(frame) - 50),(175,175,175),-1)
    frame=cv2.putText(frame, "buy CEO a beer --> PayID: friendlyantz@up.me", (30, len(frame) - 20),fnt,1.0,(255,127,0),2)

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
    ok, encoded_image = cv2.imencode(".jpg", frame)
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

@app.route("/stream")
def streamFrames():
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

@app.route("/live")
def live():
    # Same interval number the page's script uses, so even the first image
    # is a shared URL. A bare /latest.jpg would sit in browser caches for
    # hours, because Cloudflare raises the browser max-age to 4 h.
    bucket = int(time.time() // SNAPSHOT_MAX_AGE_S)
    return render_template("live.html", interval_s=SNAPSHOT_MAX_AGE_S, bucket=bucket)

PICTURE_DIRECTORY = '/home/anton/Desktop'
@app.route('/')
def index():
    return send_from_directory(PICTURE_DIRECTORY , 'test.jpg')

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
