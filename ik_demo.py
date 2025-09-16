import numpy as np
import cv2
from math import cos, sin, atan2, sqrt, pi

# --- Canvas / scale ---
W, H = 900, 900
SCALE = 320.0
ORIGIN = (W // 2, H // 2)

# --- Link lengths (meters-ish) ---
L1 = 0.60
L2 = 0.45
L3 = 0.35   # used only in the 3R redundant case

# --- Interaction state ---
state = {
    "mode": 1,            # 1 = 2R, 2 = 3R redundant
    "elbow_up": False,    # False = elbow-down
    "gamma_pct": 0.5,     # 0..1 interpolation within feasible γ-range (mode 2)
    "px": 0.7,            # target x (world coords)
    "py": 0.1,            # target y
    "locked": False,      # Space toggles
    "dark": True,        # 'd' toggles theme
    "show_help": False,    # 'h' toggles help HUD
}

EPS = 1e-3  # small tolerance for dextrous detection

# ----------------- Theme / palette -----------------

def make_palette(dark: bool):
    if dark:
        return {
            "bg": (0, 0, 0),
            "fg": (255, 255, 255),
            "guide0": (90, 90, 90),    # 2R annulus rings
            "guide1": (120, 120, 120), # 3R reach rings
            "dex": (160, 160, 160),    # dextrous-band boundaries
            "hud1": (235, 235, 235),
            "hud2": (200, 200, 200),
            "hint": (140, 140, 140),
            "joint": (230, 230, 230),
            "wrist_arc": (200, 220, 255),
        }
    else:
        return {
            "bg": (255, 255, 255),
            "fg": (0, 0, 0),
            "guide0": (220, 220, 220),
            "guide1": (235, 235, 235),
            "dex": (150, 150, 150),
            "hud1": (50, 50, 50),
            "hud2": (80, 80, 80),
            "hint": (140, 140, 140),
            "joint": (40, 40, 40),
            "wrist_arc": (180, 200, 255),
        }

PAL = make_palette(state["dark"])  # refreshed each render

# ----------------- Helpers -----------------

def clamp(x, lo, hi):
    return max(lo, min(hi, x))

def to_px(p):
    """World (meters-ish) -> pixel coords."""
    x, y = p
    return int(ORIGIN[0] + x * SCALE), int(ORIGIN[1] - y * SCALE)

def law_of_cos_clamped(c):
    """acos with numeric clamping."""
    c = float(clamp(c, -1.0, 1.0))
    return np.arccos(c)

def wrap_angle(a):
    return (a + pi) % (2 * pi) - pi

# ----------------- Analytic IK -----------------

def solve_2r(px, py, l1, l2, elbow_up=False):
    """
    Standard 2R planar IK (position only).
    Returns (q1, q2) or None if unreachable.
    q1: shoulder from +x, q2: relative elbow angle.
    """
    r2 = px * px + py * py
    r = sqrt(r2)
    if r > l1 + l2 + 1e-9 or r < abs(l1 - l2) - 1e-9:
        return None

    c2 = (r2 - l1 * l1 - l2 * l2) / (2 * l1 * l2)
    q2 = law_of_cos_clamped(c2)
    if elbow_up:
        q2 = -q2

    k1 = l1 + l2 * cos(q2)
    k2 = l2 * sin(q2)
    q1 = atan2(py, px) - atan2(k2, k1)
    return (q1, q2)

def feasible_gamma_range(px, py, l1, l2, l3):
    """
    3R redundant (position-only). Parameterize by distal absolute angle γ.
    Wrist point: pw = p - l3*[cos γ, sin γ] must lie in the 2R annulus [|l1-l2|, l1+l2].
    Return (alpha, Δmin, Δmax) such that admissible γ satisfy |γ - alpha| ∈ [Δmin, Δmax].
    None if unreachable.
    """
    rho = sqrt(px * px + py * py) + 1e-12
    rmin = abs(l1 - l2)
    rmax = l1 + l2
    alpha = atan2(py, px)

    # From r^2 = rho^2 + l3^2 - 2 rho l3 cos(δ), δ = γ - alpha
    c_low  = (rho * rho + l3 * l3 - rmax * rmax) / (2 * rho * l3)   # need cos δ ≥ c_low
    c_high = (rho * rho + l3 * l3 - rmin * rmin) / (2 * rho * l3)   # and cos δ ≤ c_high
    c_low  = max(-1.0, min(1.0, c_low))
    c_high = max(-1.0, min(1.0, c_high))
    if c_low > c_high:
        return None

    dmin = float(np.arccos(c_high))
    dmax = float(np.arccos(c_low))
    return (alpha, dmin, dmax)

def pick_gamma(alpha, dmin, dmax, pct):
    """
    Map pct∈[0,1] to an admissible γ for the general (non-dextrous) case.
    Uses the two symmetric lobes: [-dmax,-dmin] and [dmin,dmax].
    """
    pct = clamp(pct, 0.0, 1.0)
    if pct <= 0.5:
        t = pct / 0.5
        delta = -(dmax * (1.0 - t) + dmin * t)
    else:
        t = (pct - 0.5) / 0.5
        delta = (dmin * (1.0 - t) + dmax * t)
    return wrap_angle(alpha + delta)

def is_dextrous(px, py, l1, l2, l3):
    """
    Dextrous = target admits ALL orientations γ (full 0..2π).
    In our parameterization that means δ ∈ [-π, π] -> dmin≈0 and dmax≈π.
    """
    fr = feasible_gamma_range(px, py, l1, l2, l3)
    if fr is None:
        return False
    _, dmin, dmax = fr
    return (dmin <= EPS) and (abs(dmax - pi) <= EPS)

def solve_3r(px, py, l1, l2, l3, gamma_pct, elbow_up=False):
    """
    3R redundant solution: choose γ within feasible range, then 2R to wrist.
    Returns (q1, q2, q3, (alpha, dmin, dmax, gamma)) or None.
    In dextrous regions, γ is mapped linearly over [-π, π) and wraps with pct.
    """
    fr = feasible_gamma_range(px, py, l1, l2, l3)
    if fr is None:
        return None
    alpha, dmin, dmax = fr

    # Dextrous? -> γ loops continuously as pct wraps mod 1
    if (dmin <= EPS) and (abs(dmax - pi) <= EPS):
        delta = ((gamma_pct % 1.0) * 2.0 * pi) - pi  # [-π, π)
        gamma = wrap_angle(alpha + delta)
    else:
        gamma = pick_gamma(alpha, dmin, dmax, gamma_pct)
    wx = px - l3 * cos(gamma)
    wy = py - l3 * sin(gamma)
    sol = solve_2r(wx, wy, l1, l2, elbow_up=elbow_up)
    if sol is None:
        return None
    q1, q2 = sol
    q3 = wrap_angle(gamma - (q1 + q2))
    return (q1, q2, q3, (alpha, dmin, dmax, gamma))

# ----------------- Drawing -----------------

def draw_circle(img, center, radius, color, thickness=1):
    if radius > 0:
        cv2.circle(img, center, int(radius), color, thickness, cv2.LINE_AA)

def draw_link(img, p0, p1, color=(200, 255, 200), thickness=6):
    cv2.line(img, to_px(p0), to_px(p1), color, thickness, cv2.LINE_AA)
    cv2.circle(img, to_px(p0), 8, PAL["joint"], -1, cv2.LINE_AA)
    cv2.circle(img, to_px(p1), 8, PAL["joint"], -1, cv2.LINE_AA)

# ----------------- UI -----------------

def on_mouse(event, x, y, flags, param):
    # Always update target on mouse move unless locked.
    if event == cv2.EVENT_MOUSEMOVE and not state["locked"]:
        wx = (x - ORIGIN[0]) / SCALE
        wy = (ORIGIN[1] - y) / SCALE
        state["px"], state["py"] = wx, wy
    # Also allow single-click reposition even when locked (doesn't start continuous tracking).
    if event == cv2.EVENT_LBUTTONDOWN:
        wx = (x - ORIGIN[0]) / SCALE
        wy = (ORIGIN[1] - y) / SCALE
        state["px"], state["py"] = wx, wy

def render():
    global PAL
    PAL = make_palette(state["dark"])

    img = np.full((H, W, 3), PAL["bg"], dtype=np.uint8)
    px, py = state["px"], state["py"]
    target_px = to_px((px, py))

    # base
    cv2.circle(img, ORIGIN, 10, PAL["fg"], -1, cv2.LINE_AA)

    rmin = abs(L1 - L2)
    rmax = (L1 + L2)

    rmin_2r_px = rmin * SCALE
    rmax_2r_px = rmax * SCALE

    dextrous_here = False

    if state["mode"] == 1:  # 2R
        draw_circle(img, ORIGIN, rmin_2r_px, PAL["guide0"], 1)
        draw_circle(img, ORIGIN, rmax_2r_px, PAL["guide0"], 1)
        sol = solve_2r(px, py, L1, L2, elbow_up=state["elbow_up"])
        reachable = sol is not None
        cv2.circle(img, target_px, 7, (40, 170, 40) if reachable else (40, 40, 220), -1, cv2.LINE_AA)
        if reachable:
            q1, q2 = sol
            p1 = (L1 * cos(q1), L1 * sin(q1))
            p2 = (p1[0] + L2 * cos(q1 + q2), p1[1] + L2 * sin(q1 + q2))
            draw_link(img, (0.0, 0.0), p1, (160, 210, 255))
            draw_link(img, p1, p2, (160, 255, 160))

    else:  # 3R redundant
        # 3R reach ring (inner/outer)
        draw_circle(img, ORIGIN, (max(0.0, rmin - L3)) * SCALE, PAL["guide1"], 1)
        draw_circle(img, ORIGIN, (rmax + L3) * SCALE, PAL["guide1"], 1)

        # 2R annulus (for reference)
        draw_circle(img, ORIGIN, rmin_2r_px, PAL["guide0"], 1)
        draw_circle(img, ORIGIN, rmax_2r_px, PAL["guide0"], 1)

        # --- Dextrous-band boundaries: r_dex_in = rmin + L3, r_dex_out = rmax - L3 ---
        r_dex_in = max(0.0, rmin + L3)
        r_dex_out = max(0.0, rmax - L3)
        if r_dex_in > 0:
            draw_circle(img, ORIGIN, r_dex_in * SCALE, PAL["dex"], 1)
        if r_dex_out > 0:
            draw_circle(img, ORIGIN, r_dex_out * SCALE, PAL["dex"], 1)

        fr = feasible_gamma_range(px, py, L1, L2, L3)
        reachable = fr is not None
        cv2.circle(img, target_px, 7, (40, 170, 40) if reachable else (40, 40, 220), -1, cv2.LINE_AA)

        if reachable:
            alpha, dmin, dmax = fr
            dextrous_here = (dmin <= EPS) and (abs(dmax - pi) <= EPS)
            q = solve_3r(px, py, L1, L2, L3, state["gamma_pct"], elbow_up=state["elbow_up"])
            if q is not None:
                q1, q2, q3, (alpha, dmin, dmax, gamma) = q

                # visualize admissible wrist arc (two lobes)
                for t in np.linspace(-dmax, -dmin, 40):
                    wx = px - L3 * cos(alpha + t)
                    wy = py - L3 * sin(alpha + t)
                    cv2.circle(img, to_px((wx, wy)), 2, PAL["wrist_arc"], -1, cv2.LINE_AA)
                for t in np.linspace(dmin, dmax, 40):
                    wx = px - L3 * cos(alpha + t)
                    wy = py - L3 * sin(alpha + t)
                    cv2.circle(img, to_px((wx, wy)), 2, PAL["wrist_arc"], -1, cv2.LINE_AA)

                # draw links
                p1 = (L1 * cos(q1), L1 * sin(q1))
                p2 = (p1[0] + L2 * cos(q1 + q2), p1[1] + L2 * sin(q1 + q2))
                p3 = (p2[0] + L3 * cos(q1 + q2 + q3), p2[1] + L3 * sin(q1 + q2 + q3))
                draw_link(img, (0.0, 0.0), p1, (160, 210, 255))
                draw_link(img, p1, p2, (160, 255, 160))
                draw_link(img, p2, p3, (255, 200, 160))
                cv2.circle(img, to_px(p2), 5, PAL["joint"], -1, cv2.LINE_AA)  # wrist marker

    # HUD (toggleable)
    if state["show_help"]:
        mode_txt = "2R (a)" if state["mode"] == 1 else "3R redundant (b)"
        elbow_txt = "elbow UP" if state["elbow_up"] else "elbow DOWN"
        lock_txt = "LOCKED" if state["locked"] else "LIVE (follows mouse)"
        hud = f"mode: {mode_txt}    toggle: 1/2    {elbow_txt} (t)    target: {lock_txt} (Space)    theme: {'dark' if state['dark'] else 'light'} (d)"
        if state["mode"] == 2:
            hud += f"    gamma %: {int(state['gamma_pct'] * 100)}  (-/=){' [wrap]' if dextrous_here else ''}"
        cv2.putText(img, hud, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, PAL["hud1"], 2, cv2.LINE_AA)
        cv2.putText(img, "Move mouse to steer target.  r: reset   d: dark/light   h: hide help   q/ESC: quit",
                    (20, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, PAL["hud2"], 1, cv2.LINE_AA)
    else:
        cv2.putText(img, "h: help", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, PAL["hint"], 1, cv2.LINE_AA)

    return img

def main():
    cv2.namedWindow("Planar IK Demo", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Planar IK Demo", W, H)
    cv2.setMouseCallback("Planar IK Demo", on_mouse)

    def adjust_gamma_pct(delta):
        # Wrap only if dextrous; otherwise clamp.
        if state["mode"] == 2:
            if is_dextrous(state["px"], state["py"], L1, L2, L3):
                state["gamma_pct"] = (state["gamma_pct"] + delta) % 1.0
            else:
                state["gamma_pct"] = clamp(state["gamma_pct"] + delta, 0.0, 1.0)

    while True:
        img = render()
        cv2.imshow("Planar IK Demo", img)
        key = cv2.waitKey(15) & 0xFF

        if key == 27 or key == ord('q'):
            break
        elif key == ord('1'):
            state["mode"] = 1
        elif key == ord('2'):
            state["mode"] = 2
        elif key == ord('t'):
            state["elbow_up"] = not state["elbow_up"]
        elif key == ord('r'):
            state["px"], state["py"] = 0.7, 0.1
        elif key == ord('=') or key == ord('+'):
            adjust_gamma_pct(+0.03)
        elif key == ord('-') or key == ord('_'):
            adjust_gamma_pct(-0.03)
        elif key == ord('d'):
            state["dark"] = not state["dark"]
        elif key == ord('h'):
            state["show_help"] = not state["show_help"]
        elif key == 32:  # Space toggles lock
            state["locked"] = not state["locked"]

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
