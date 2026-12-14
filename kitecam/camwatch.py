"""A private ntfy alert when the camera stops: no sample saved for
DOWN_AFTER_S while it's light (webcam/app.py saves one a minute while the
sun is above sun.DAYLIGHT_ELEVATION), again every REMIND_S while it stays
down, and a note when pictures are back.

It goes to its own topic, "alert_topic" in config.json's "ntfy", never to
the kite topic, which anyone can subscribe to. Without one nothing is sent.
The labelling service runs it once a minute, so it still works when the
camera server is stuck. On 14 Dec 2026 the camera daemon kept the camera
"in use" after a restart, and nothing was seen from first light to noon.

    python3 camwatch.py          what it sees now, without sending
    python3 camwatch.py --test   send a test alert
"""
import json
import os
import sys
import time

import notify
import sun

CHECK_EVERY_S = 60
DOWN_AFTER_S = 10 * 60
REMIND_S = 3 * 3600
HINT = "If the camera daemon is stuck: stop onlycams-server, restart nvargus-daemon, start onlycams-server."


def config(config_path):
    """The ntfy settings with the alert topic as "topic", or None."""
    try:
        with open(config_path) as f:
            cfg = json.load(f).get("ntfy") or {}
    except (OSError, ValueError, AttributeError):
        return None
    return dict(cfg, topic=cfg["alert_topic"]) if cfg.get("alert_topic") else None


def newest_sample(samples_dir, now):
    """When the newest sample was written (Unix time), from the newest day
    folder that has one, or None."""
    try:
        days = sorted((d for d in os.listdir(samples_dir) if d <= time.strftime("%Y-%m-%d", time.localtime(now))),
                      reverse=True)
    except OSError:
        return None
    for day in days[:2]:
        try:
            times = [e.stat().st_mtime for e in os.scandir(os.path.join(samples_dir, day)) if e.name.endswith(".jpg")]
        except OSError:
            continue
        if times:
            return max(times)
    return None


def at(t, now):
    """HH:MM, with the weekday when it isn't today."""
    same_day = time.strftime("%Y-%m-%d", time.localtime(t)) == time.strftime("%Y-%m-%d", time.localtime(now))
    return time.strftime("%H:%M" if same_day else "%a %H:%M", time.localtime(t))


def due(config_path, samples_dir, state, now):
    """(message, new state) if an alert or all-clear is due, else None."""
    last = newest_sample(samples_dir, now)
    light = sun.is_daylight(config_path, now) and sun.is_daylight(config_path, now - DOWN_AFTER_S)
    down = light and (last is None or now - last >= DOWN_AFTER_S)
    alerted = state.get("alerted")
    if down and (alerted is None or now - alerted >= REMIND_S):
        if last is None:
            what = "No picture saved at all."
        elif at(last, now) != at(last, last):
            what = "No picture today; the last was at %s." % at(last, now)
        else:
            what = "No picture for %d minutes, the last at %s." % ((now - last) // 60, at(last, now))
        msg = {"title": "Kite cam: camera down", "message": what + " " + HINT, "tags": ["warning"], "priority": 4}
        return msg, {"alerted": now, "last_seen": last}
    if alerted is not None and last is not None and last > alerted:
        gap = last - (state.get("last_seen") or alerted)
        msg = {"title": "Kite cam: camera back",
               "message": "Pictures again since %s (none for about %d minutes)." % (at(last, now), gap // 60),
               "tags": ["white_check_mark"]}
        return msg, {}
    return None


def check(config_path, samples_dir, state_path, now, dry_run=False):
    """Send the message if one is due. Returns it (or what would be sent), else None."""
    cfg = config(config_path)
    if cfg is None and not dry_run:
        return None
    found = due(config_path, samples_dir, notify.load_state(state_path), now)
    if found is None:
        return None
    msg, state = found
    if dry_run:
        return msg
    notify.send(cfg, msg)
    tmp = state_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f)
    os.replace(tmp, state_path)
    print("camwatch: sent: %s" % msg["title"], flush=True)
    return msg


def run_forever(config_path, samples_dir, state_path):
    while True:
        try:
            check(config_path, samples_dir, state_path, time.time())
        except Exception as e:
            # Retried next minute; a refused send leaves the state alone.
            print("camwatch: not sent: %r" % e, flush=True)
        time.sleep(CHECK_EVERY_S)


if __name__ == "__main__":
    data = os.environ.get("KITECAM_DATA_DIR", "/srv/kitecam/data")
    config_path = os.environ.get("KITECAM_CONFIG", "/srv/kitecam/config.json")
    samples = os.environ.get("KITECAM_SAMPLES_DIR", "/srv/kitecam/samples")
    if sys.argv[1:] == ["--test"]:
        cfg = config(config_path)
        if cfg is None:
            sys.exit("no ntfy alert_topic in %s" % config_path)
        notify.send(cfg, {"title": "Kite cam: test alert", "message": "Camera alerts reach this topic.",
                          "tags": ["warning"]})
        print("sent a test alert")
    else:
        now = time.time()
        last = newest_sample(samples, now)
        print("alert topic set:", config(config_path) is not None)
        print("newest sample:", at(last, now) if last else None)
        print("state:", notify.load_state(os.path.join(data, "camwatch.json")))
        print("due now:", check(config_path, samples, os.path.join(data, "camwatch.json"), now, dry_run=True))
