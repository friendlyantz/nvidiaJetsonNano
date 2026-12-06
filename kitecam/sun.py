"""Is it daylight at the camera? Sun elevation from the usual short formula
(good to a fraction of a degree), so nothing extra to install.

The location comes from the config file on the Jetson ("location": {"lat",
"lon"}), not from git, because it names the spot. Without one, it's always
daylight, so nothing stops.
"""
import json
import math
import time

# A little below the horizon: the light is gone a few minutes after sunset.
DAYLIGHT_ELEVATION = -2.0
# The camera wakes at first light and sleeps after dusk (civil twilight): by
# then you can see the water, for people checking before an early session.
CAMERA_ELEVATION = -6.0
_cache = {"read": 0.0, "location": None}


def elevation(lat, lon, when=None):
    """Sun elevation in degrees at lat, lon (degrees, east positive) at Unix
    time when (default now)."""
    t = time.time() if when is None else when
    d = (t - 946728000.0) / 86400.0  # days since 2000-01-01 12:00 UTC
    g = math.radians((357.529 + 0.98560028 * d) % 360)           # mean anomaly
    q = (280.459 + 0.98564736 * d) % 360                          # mean longitude
    ecl = math.radians(q + 1.915 * math.sin(g) + 0.020 * math.sin(2 * g))
    obl = math.radians(23.439 - 0.00000036 * d)
    ra = math.atan2(math.cos(obl) * math.sin(ecl), math.cos(ecl))
    dec = math.asin(math.sin(obl) * math.sin(ecl))
    sidereal = math.radians(((18.697374558 + 24.06570982441908 * d) % 24) * 15 + lon)
    hour_angle = sidereal - ra
    la = math.radians(lat)
    return math.degrees(math.asin(math.sin(la) * math.sin(dec) +
                                  math.cos(la) * math.cos(dec) * math.cos(hour_angle)))


def location(config_path):
    """(lat, lon) from the config file, re-read every 10 minutes; or None."""
    if time.time() - _cache["read"] >= 600:
        _cache["read"] = time.time()
        try:
            with open(config_path) as f:
                loc = json.load(f)["location"]
            _cache["location"] = (float(loc["lat"]), float(loc["lon"]))
        except (OSError, ValueError, KeyError, TypeError):
            _cache["location"] = None
    return _cache["location"]


def is_daylight(config_path, when=None, above=DAYLIGHT_ELEVATION):
    loc = location(config_path)
    return loc is None or elevation(loc[0], loc[1], when) >= above


def light_span(config_path, above, when=None):
    """(first light, dusk) on the local day of Unix time when (default now),
    to the minute: when the sun is above `above` degrees. None without a
    location, or if it isn't that day."""
    loc = location(config_path)
    if loc is None:
        return None
    lt = time.localtime(time.time() if when is None else when)
    midnight = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 0, 0, 0, 0, 0, -1))
    up = [m for m in range(24 * 60) if elevation(loc[0], loc[1], midnight + m * 60) >= above]
    if not up:
        return None
    return midnight + up[0] * 60, midnight + (up[-1] + 1) * 60


def next_light(config_path, above, when=None):
    """When the sun next rises past above degrees (Unix time, to the minute),
    or None without a location."""
    loc = location(config_path)
    if loc is None:
        return None
    t = time.time() if when is None else when
    dark = elevation(loc[0], loc[1], t) < above
    for minute in range(1, 2 * 24 * 60 + 1):
        light = elevation(loc[0], loc[1], t + minute * 60) >= above
        if light and dark:
            return t + minute * 60
        dark = dark or not light  # in daylight, wait for dusk first
    return None
