"""
3Dconnexion 3D mice (SpaceMouse, SpacePilot, SpaceNavigator...) without the 3Dconnexion SDK.

The device is read directly over USB HID with the optional `hidapi` package
(pip install hidapi), so nothing else needs installing. This module has no Qt in it: it
decodes the device's reports and turns them into camera moves. gui/spacemouse.py
connects it to the windows.

Raw HID axes (right-handed): x = right, y = towards you, z = down; rotations are about
those axes. Mapped to the screen: x -> right, -z (lifting the cap) -> up, y (pulling the
cap towards you) -> towards the viewer.
"""

import math

import numpy as np

VENDORS = (0x046D, 0x256F)        # Logitech (older 3Dconnexion devices) and 3Dconnexion

# product id -> (name, number of buttons it has if it's a simple two-button device)
DEVICES = {
    0xC603: "SpaceMouse Plus XT", 0xC605: "CADman", 0xC606: "SpaceMouse Classic",
    0xC621: "SpaceBall 5000", 0xC623: "SpaceTraveler", 0xC625: "SpacePilot",
    0xC626: "SpaceNavigator", 0xC627: "SpaceExplorer", 0xC628: "SpaceNavigator for Notebooks",
    0xC629: "SpacePilot Pro", 0xC62B: "SpaceMouse Pro", 0xC62E: "SpaceMouse Wireless",
    0xC62F: "SpaceMouse Wireless", 0xC631: "SpaceMouse Pro Wireless",
    0xC632: "SpaceMouse Pro Wireless", 0xC633: "SpaceMouse Enterprise",
    0xC635: "SpaceMouse Compact", 0xC636: "SpaceMouse Module", 0xC638: "SpaceMouse Pro Wireless",
    0xC63A: "SpaceMouse Wireless", 0xC641: "SpaceMouse", 0xC652: "3Dconnexion Universal Receiver",
}
TWO_BUTTON = {0xC626, 0xC628, 0xC62E, 0xC62F, 0xC635, 0xC63A, 0xC641}

# 3Dconnexion's standard button numbering (bit index in the button report)
BUTTON_NAMES = {
    0: "Menu", 1: "Fit", 2: "Top", 3: "Left", 4: "Right", 5: "Front", 6: "Bottom",
    7: "Back", 8: "Roll", 9: "Roll back", 10: "Iso", 11: "Iso 2",
    12: "1", 13: "2", 14: "3", 15: "4", 16: "5", 17: "6", 18: "7", 19: "8", 20: "9",
    21: "10", 22: "Esc", 23: "Alt", 24: "Shift", 25: "Ctrl", 26: "Rotation",
    27: "Pan/Zoom", 28: "Dominant", 29: "+", 30: "-",
}

# what each button does by default (anything else: nothing)
DEFAULT_ACTIONS = {
    "Menu": "settings", "Fit": "fit", "Top": "top", "Left": "left", "Right": "right",
    "Front": "front", "Bottom": "bottom", "Back": "back", "Roll": "roll", "Roll back":
    "roll_back", "Iso": "iso", "Iso 2": "iso", "Rotation": "toggle_rotation",
    "Pan/Zoom": "toggle_pan", "Dominant": "toggle_dominant", "+": "faster", "-": "slower",
}
TWO_BUTTON_ACTIONS = {"Left": "fit", "Right": "iso"}

FULL_SCALE = 350.0                # roughly the largest value a device reports


def available():
    """True if the hidapi package (imported as 'hid') is installed."""
    import importlib.util

    try:
        return importlib.util.find_spec("hid") is not None
    except Exception:
        return False


def _int16(lo, hi):
    v = lo | (hi << 8)
    return v - 65536 if v >= 32768 else v


class State:
    """Latest axis values (raw, about +/-350) and buttons held, from the device reports."""

    def __init__(self, two_button=False):
        self.t = np.zeros(3)
        self.r = np.zeros(3)
        self.buttons = 0
        self.two_button = two_button

    def feed(self, data):
        """Decode one HID report. Returns the button names newly pressed by it."""
        if not data:
            return []
        rid = data[0]
        if rid == 1 and len(data) >= 7:
            self.t = np.array([_int16(data[1], data[2]), _int16(data[3], data[4]),
                               _int16(data[5], data[6])], float)
            if len(data) >= 13:            # newer devices send all six axes at once
                self.r = np.array([_int16(data[7], data[8]), _int16(data[9], data[10]),
                                   _int16(data[11], data[12])], float)
        elif rid == 2 and len(data) >= 7:
            self.r = np.array([_int16(data[1], data[2]), _int16(data[3], data[4]),
                               _int16(data[5], data[6])], float)
        elif rid == 3:
            bits = 0
            for i, b in enumerate(data[1:5]):
                bits |= b << (8 * i)
            new = bits & ~self.buttons
            self.buttons = bits
            return [self.button_name(i) for i in range(32) if new >> i & 1]
        return []

    def button_name(self, i):
        if self.two_button:
            return {0: "Left", 1: "Right"}.get(i, f"Button {i + 1}")
        return BUTTON_NAMES.get(i, f"Button {i + 1}")


class Device:
    """An open 3D mouse. read() decodes everything waiting and returns new button presses."""

    def __init__(self, info):
        import hid

        self.info = info
        self.name = DEVICES.get(info["product_id"], info.get("product_string") or "3D mouse")
        self.state = State(info["product_id"] in TWO_BUTTON)
        self._dev = hid.device()
        self._dev.open_path(info["path"])
        self._dev.set_nonblocking(1)

    def read(self, max_reports=64):
        pressed = []
        for _ in range(max_reports):
            data = self._dev.read(64)
            if not data:
                break
            pressed += self.state.feed(data)
        return pressed

    def close(self):
        try:
            self._dev.close()
        except Exception:
            pass


def find():
    """HID info dicts for connected 3D mice, best interface first."""
    import hid

    found = []
    for vid in VENDORS:
        for d in hid.enumerate(vid, 0):
            if d["product_id"] in DEVICES:
                found.append(d)
    # a device can show up once per interface; the multi-axis one is usage page 1, usage 8
    found.sort(key=lambda d: (d["product_id"], 0 if (d.get("usage_page"), d.get("usage"))
                              == (1, 8) else 1))
    best = {}
    for d in found:
        best.setdefault(d["product_id"], d)
    return list(best.values())


def open_first():
    """Open the first 3D mouse found: (Device, None) or (None, reason)."""
    if not available():
        return None, "the hidapi package isn't installed (pip install hidapi)"
    try:
        infos = find()
    except Exception as e:
        return None, f"couldn't list USB devices ({e})"
    if not infos:
        return None, "no 3D mouse found"
    errors = []
    for info in infos:
        try:
            return Device(info), None
        except Exception as e:
            errors.append(f"{DEVICES.get(info['product_id'], '3D mouse')}: {e}")
    return None, "found but couldn't open it - " + "; ".join(errors)


# ---------------------------------------------------------------------------------------
# turning the axes into camera moves
# ---------------------------------------------------------------------------------------

DEFAULTS = {
    "speed": 1.0,          # overall
    "deadzone": 0.04,      # fraction of full scale ignored around the rest position
    "pan": True, "zoom": True, "rotate": True,
    "dominant": False,     # only the strongest motion at a time
    "invert_pan_x": False, "invert_pan_y": False, "invert_zoom": False,
    "invert_tilt": False, "invert_spin": False, "invert_roll": False,
}


def shape(v, deadzone):
    """Raw axis values -> -1..1 with a dead zone and a gentle curve for fine control."""
    v = np.clip(np.asarray(v, float) / FULL_SCALE, -1, 1)
    a = np.clip((np.abs(v) - deadzone) / (1 - deadzone), 0, 1)
    return np.sign(v) * a ** 1.6


def screen_motion(t, r, cfg):
    """
    Raw device axes -> motion in screen terms, each -1..1:
    pan_x (object moves right), pan_y (up), zoom (towards you), tilt (about the screen's
    right axis), spin (about its up axis), roll (about the view direction).
    The object follows the cap, as in "object mode".
    """
    t = shape(t, cfg["deadzone"])
    r = shape(r, cfg["deadzone"])
    m = {"pan_x": t[0], "pan_y": -t[2], "zoom": t[1],
         "tilt": r[0], "spin": -r[2], "roll": r[1]}
    for k, inv in (("pan_x", "invert_pan_x"), ("pan_y", "invert_pan_y"),
                   ("zoom", "invert_zoom"), ("tilt", "invert_tilt"),
                   ("spin", "invert_spin"), ("roll", "invert_roll")):
        if cfg[inv]:
            m[k] = -m[k]
    if not cfg["pan"]:
        m["pan_x"] = m["pan_y"] = 0.0
    if not cfg["zoom"]:
        m["zoom"] = 0.0
    if not cfg["rotate"]:
        m["tilt"] = m["spin"] = m["roll"] = 0.0
    if cfg["dominant"]:
        k = max(m, key=lambda k: abs(m[k]))
        m = {j: (v if j == k else 0.0) for j, v in m.items()}
    return m


def _rotation(axis, angle):
    axis = np.asarray(axis, float)
    n = np.linalg.norm(axis)
    if n < 1e-12 or angle == 0:
        return np.eye(3)
    k = axis / n
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def move_camera(cam, m, dt, speed=1.0, centre=None):
    """
    Apply one time step of motion m (from screen_motion) to a vtkCamera.
    Rotation is about 'centre' (default: the camera's focal point).
    Returns True if the camera moved.
    """
    if not any(abs(v) > 0 for v in m.values()):
        return False
    pos = np.array(cam.GetPosition())
    foc = np.array(cam.GetFocalPoint())
    up = np.array(cam.GetViewUp())
    fwd = foc - pos
    dist = np.linalg.norm(fwd)
    if dist < 1e-12:
        return False
    fwd /= dist
    right = np.cross(fwd, up)
    right /= max(np.linalg.norm(right), 1e-12)
    up = np.cross(right, fwd)
    back = -fwd                        # towards the viewer

    # pan: a full push moves the object about one view height per second
    if cam.GetParallelProjection():
        height = 2 * cam.GetParallelScale()
    else:
        height = 2 * dist * math.tan(math.radians(cam.GetViewAngle()) / 2)
    shift = (m["pan_x"] * right + m["pan_y"] * up) * height * 0.9 * speed * dt
    pos, foc = pos - shift, foc - shift          # object right = camera left

    # rotate: the object turns with the cap, up to about 150 degrees a second
    rate = math.radians(150) * speed * dt
    omega = (m["tilt"] * right + m["spin"] * up + m["roll"] * back) * rate
    ang = np.linalg.norm(omega)
    if ang > 0:
        R = _rotation(omega / ang, -ang)          # the camera turns the other way
        c = foc if centre is None else np.asarray(centre, float)
        pos = c + R @ (pos - c)
        foc = c + R @ (foc - c)
        up = R @ up

    cam.SetPosition(*pos)
    cam.SetFocalPoint(*foc)
    cam.SetViewUp(*up)
    # zoom: pulling the cap towards you brings the object closer
    if m["zoom"]:
        factor = math.exp(1.6 * m["zoom"] * speed * dt)
        if cam.GetParallelProjection():
            cam.SetParallelScale(cam.GetParallelScale() / factor)
        else:
            cam.Dolly(factor)
    cam.OrthogonalizeViewUp()
    return True
