"""
================================================================================
 MUSE'S VERSION — AUTOMATED BOUNDARY EXTRACTION (for comparison)
================================================================================
 Written by Muse (Ryan's AI agent) on Dec 22, 2026, at Ryan's request, as a
 side-by-side reference implementation to compare against Ryan's own file:

     Ryan's file : 2D_coordinates_3D_coordinates.py   (manual 4-corner clicks)
     This file   : muse_auto_boundary_extraction.py   (automated contours)

 THE COMPARISON IS DELIBERATELY NARROW. Everything geometric is IDENTICAL to
 Ryan's pipeline — same camera matrix K, same locked markers m_0..m_3, same
 SVD pose estimation, same ray-cylinder intersection, same unwrapping frame
 (s = R * theta, z measured from M0 along the axis), same 43.3 cm clamp rule.
 The ONLY thing that changes is how the patch boundary is obtained:

     Ryan : 4 hand-clicked corners -> centroid CCW sort -> Shoelace
     Muse : OpenCV segmentation -> full contour, NATIVE point order kept
            (no centroid sorting — per Dr. Congress, Dec 7, 2026: centroid
            sorting is wrong for irregular/concave shapes) -> Shoelace

 Outputs (printed + saved to ./muse_outputs/):
     * image-load verification line (path, dimensions)
     * segmentation diagnostics for every strategy tried
     * auto area, RAW and CLAMPED, side by side
     * count / % of boundary points outside the cylinder's axial limits
     * comparison table: Auto vs Ryan's manual baseline vs ground truth
     * overlay image (contour drawn on the photo) and unwrapped-contour plot
       — the deliverable figures Dr. Congress asked for on Dec 7, 2026

 SCOPE NOTE: v1 targets Box II on IMG_2667.JPG, because that is the image and
 calibration locked in Ryan's repo file. Box I can be added by dropping in its
 image path, camera constants, markers, and ground truth in CONFIG below.

 Run:  python3 muse_auto_boundary_extraction.py [optional_image_path]
================================================================================
"""

import os
import sys

import cv2
import numpy as np

# ----------------------------------------------------------------------------
# CONFIG — copied 1:1 from Ryan's 2D_coordinates_3D_coordinates.py so the
# geometry is byte-for-byte the same method. Do not "improve" these; the whole
# point is that only the boundary acquisition differs.
# ----------------------------------------------------------------------------
IMG_WIDTH = 3024
IMG_HEIGHT = 4032
RADIUS = 4.25        # cm
PIPE_LENGTH = 43.3   # cm

FX, FY = 3272.5, 3389.7
CX, CY = 1508, 2349

K = np.array([[FX, 0, CX],
              [0, FY, CY],
              [0, 0, 1]], dtype=np.float64)

LOCKED_MARKERS = {           # pixel coords, same as Ryan's verified run
    'm_0': (1381, 1107),
    'm_1': (1414, 1475),
    'm_2': (1435, 1688),
    'm_3': (1444, 1824),
}
REFERENCE_SPACING = 5.0      # cm between markers

# Ryan's stored baseline Box II clicks (his fallback in his file) — used ONLY
# to reproduce his manual result for the comparison table.
RYAN_BASELINE_CORNERS = {
    'P': (1025, 2096), 'Q': (1158, 2195), 'R': (1344, 2583), 'S': (1284, 2652),
}
GROUND_TRUTH_AREA = 72.50    # cm^2, Box II = 5.8 x 12.5 cm
GROUND_TRUTH_W, GROUND_TRUTH_H = 5.8, 12.5

IMAGE_CANDIDATES = [
    os.path.expanduser('~/Downloads/cylinder-3d-reconstruction/IMG_2667.JPG'),
    os.path.expanduser('~/Downloads/IMG_2667.JPG'),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'IMG_2667.JPG'),
]


# ----------------------------------------------------------------------------
# IMAGE LOADING — explicit verification, per Ryan's request
# ----------------------------------------------------------------------------
def load_image():
    """Try the same paths Ryan's script uses; verify the load actually worked."""
    candidates = ([sys.argv[1]] if len(sys.argv) > 1 else []) + IMAGE_CANDIDATES
    for path in candidates:
        if os.path.exists(path):
            img = cv2.imread(path)
            if img is not None:
                h, w = img.shape[:2]
                status = "OK" if (w, h) == (IMG_WIDTH, IMG_HEIGHT) else \
                    f"OK but size differs (expected {IMG_WIDTH}x{IMG_HEIGHT})"
                print(f"IMAGE LOAD: {status}")
                print(f"  path : {path}")
                print(f"  size : {w}x{h}, channels: {img.shape[2] if img.ndim == 3 else 1}")
                return img, path
            print(f"IMAGE LOAD: found file but OpenCV could not decode it: {path}")
    print("IMAGE LOAD: FAILED — IMG_2667.JPG not found in any known location:")
    for p in candidates:
        print(f"  - {p}")
    return None, None


# ----------------------------------------------------------------------------
# POSE ESTIMATION — Ryan's SVD method, unchanged
# ----------------------------------------------------------------------------
def compute_pose():
    """Replicates Ryan's pose estimation exactly: SVD relative depths from the
    second-difference system, scale locked by ||M1 - M0|| = 5 cm, axis from
    M0->M3, anchor A one radius inward from M0."""
    d_hats = {}
    for lbl, (u, v) in LOCKED_MARKERS.items():
        d = np.linalg.solve(K, np.array([[u], [v], [1]], dtype=np.float64))
        d_hats[lbl] = (d / np.linalg.norm(d)).flatten()

    d0, d1, d2, d3 = (d_hats['m_0'], d_hats['m_1'], d_hats['m_2'], d_hats['m_3'])
    B1 = np.column_stack((d0, -2 * d1, d2, np.zeros(3)))
    B2 = np.column_stack((np.zeros(3), d1, -2 * d2, d3))
    B = np.vstack((B1, B2))

    _, _, Vt = np.linalg.svd(B)
    t_rel = Vt[-1]
    if np.mean(t_rel) < 0:
        t_rel = -t_rel
    k_scale = REFERENCE_SPACING / np.linalg.norm(t_rel[1] * d1 - t_rel[0] * d0)
    t_metric = t_rel * k_scale

    M = [t_metric[i] * d for i, d in enumerate((d0, d1, d2, d3))]
    M0 = M[0]
    axis = M[3] - M[0]
    a_hat = axis / np.linalg.norm(axis)

    n_dir = -M0 - np.dot(-M0, a_hat) * a_hat
    n_hat = n_dir / np.linalg.norm(n_dir)
    A = M0 + RADIUS * n_hat

    # Unwrapping frame (same construction as Ryan's)
    u_axis = -n_hat
    u_axis = u_axis - np.dot(u_axis, a_hat) * a_hat
    u_axis = u_axis / np.linalg.norm(u_axis)
    v_axis = np.cross(a_hat, u_axis)

    print("POSE: a_hat = [%.4f, %.4f, %.4f] | A = (%.2f, %.2f, %.2f) cm"
          % (a_hat[0], a_hat[1], a_hat[2], A[0], A[1], A[2]))
    print("POSE CHECK: ||M2-M1|| = %.2f cm, ||M3-M2|| = %.2f cm, ||M3-M0|| = %.2f cm (targets 5 / 5 / 15)"
          % (np.linalg.norm(M[2] - M[1]), np.linalg.norm(M[3] - M[2]), np.linalg.norm(M[3] - M[0])))
    return M0, a_hat, A, u_axis, v_axis


# ----------------------------------------------------------------------------
# RAY-CYLINDER INTERSECTION — Ryan's formulation, unchanged
# ----------------------------------------------------------------------------
def intersect_ray_cylinder(d_hat, A, a_hat, R):
    v = np.cross(d_hat, a_hat)
    w = np.cross(-A, a_hat)
    c2 = np.dot(v, v)
    c1 = 2.0 * np.dot(v, w)
    c0 = np.dot(w, w) - R ** 2
    disc = c1 ** 2 - 4.0 * c2 * c0
    if disc < 0:
        return None, disc
    t1 = (-c1 - np.sqrt(disc)) / (2.0 * c2)
    t2 = (-c1 + np.sqrt(disc)) / (2.0 * c2)
    t_pos = [t for t in (t1, t2) if t > 0]
    if not t_pos:
        return None, disc
    return min(t_pos) * d_hat, disc


# ----------------------------------------------------------------------------
# UNWRAPPING — the part that GENERALIZES Ryan's: N points instead of 4,
# native contour order preserved, theta unwrapped continuously (np.unwrap)
# so the sequence never jumps the +-pi seam. Raw AND clamped returned.
# ----------------------------------------------------------------------------
def pixels_to_unwrapped(pixel_pts, M0, a_hat, A, u_axis, v_axis):
    """pixel_pts: (N,2) array in boundary order. Returns dict with raw and
    clamped (s, z) arrays plus the count of rays that missed the cylinder."""
    s_list, z_list, valid = [], [], []
    thetas = []
    for (u, v) in pixel_pts:
        d = np.linalg.solve(K, np.array([[u], [v], [1]], dtype=np.float64))
        d_hat = (d / np.linalg.norm(d)).flatten()
        P, _disc = intersect_ray_cylinder(d_hat, A, a_hat, RADIUS)
        if P is None:
            valid.append(False)
            thetas.append(np.nan)
            z_list.append(np.nan)
            continue
        valid.append(True)
        rel = P - A
        radial = rel - np.dot(rel, a_hat) * a_hat
        thetas.append(np.arctan2(np.dot(radial, v_axis), np.dot(radial, u_axis)))
        z_list.append(np.dot(P - M0, a_hat))

    valid = np.array(valid)
    theta = np.array(thetas, dtype=np.float64)
    # Continuous unwrapping along the contour sequence (order matters — this
    # is why the native contour order must be preserved, not re-sorted).
    good = theta[valid]
    if len(good) > 1:
        good = np.unwrap(good)
    s_valid = RADIUS * good
    z_valid = np.array(z_list, dtype=np.float64)[valid]

    s_raw, z_raw = s_valid, z_valid.copy()
    z_clamped = np.clip(z_raw, 0.0, PIPE_LENGTH)
    n_outside = int(np.sum((z_raw < 0.0) | (z_raw > PIPE_LENGTH)))
    return {
        's_raw': s_raw, 'z_raw': z_raw,
        's_clamped': s_valid, 'z_clamped': z_clamped,
        'n_points': int(valid.sum()),
        'n_missed': int((~valid).sum()),
        'n_outside': n_outside,
        'pct_outside': (100.0 * n_outside / max(valid.sum(), 1)),
    }


def shoelace(s, z):
    """Polygon area from points IN THE GIVEN ORDER. No sorting anywhere —
    sorting is exactly what this file exists to avoid."""
    return 0.5 * abs(np.dot(s, np.roll(z, 1)) - np.dot(z, np.roll(s, 1)))


# ----------------------------------------------------------------------------
# SEGMENTATION — the genuinely new part. Strategy cascade: each strategy
# produces a mask; the patch contour is selected by plausibility (size,
# solidity, rectangularity) and every strategy's diagnostics are printed so
# the choice is auditable, not magic.
# ----------------------------------------------------------------------------
def _clean(mask):
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    return mask


def candidate_masks(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    masks = {}
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks['otsu'] = _clean(otsu)
    masks['otsu_inv'] = _clean(cv2.bitwise_not(otsu))
    adapt = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY, 151, -10)
    masks['adaptive'] = _clean(adapt)
    masks['adaptive_inv'] = _clean(cv2.bitwise_not(adapt))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    _, sat = cv2.threshold(hsv[:, :, 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks['hsv_sat_inv'] = _clean(cv2.bitwise_not(sat))
    return masks


def largest_plausible_contour(mask, img_area):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    best = None
    for c in contours:
        area = cv2.contourArea(c)
        if not (0.002 * img_area < area < 0.50 * img_area):
            continue
        if best is None or area > cv2.contourArea(best):
            best = c
    return best


def segment_patch(img):
    img_area = img.shape[0] * img.shape[1]
    print("\nSEGMENTATION DIAGNOSTICS (largest plausible contour per strategy):")
    print(f"{'strategy':<14} {'area %':>7} {'solidity':>9} {'rect.':>6} {'points':>7}")
    scored = []
    for name, mask in candidate_masks(img).items():
        c = largest_plausible_contour(mask, img_area)
        if c is None:
            print(f"{name:<14} {'--':>7} (no contour in plausible size range)")
            continue
        area = cv2.contourArea(c)
        hull_area = cv2.contourArea(cv2.convexHull(c)) or 1.0
        solidity = area / hull_area
        rect = cv2.minAreaRect(c)
        rect_area = rect[1][0] * rect[1][1] or 1.0
        rectangularity = area / rect_area
        print(f"{name:<14} {100 * area / img_area:>6.2f}% {solidity:>9.3f} "
              f"{rectangularity:>6.3f} {len(c):>7}")
        # Plausibility: a paper patch is solid and roughly rectangular.
        score = solidity * rectangularity
        scored.append((score, name, c))
    if not scored:
        return None, None
    scored.sort(key=lambda t: t[0], reverse=True)
    score, name, contour = scored[0]
    print(f"SELECTED: {name} (solidity x rectangularity = {score:.3f})")
    return contour, name


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    img, path = load_image()
    if img is None:
        sys.exit(1)

    M0, a_hat, A, u_axis, v_axis = compute_pose()

    # --- Ryan's manual baseline, reproduced through the same geometry -------
    base_px = np.array([RYAN_BASELINE_CORNERS[l] for l in ['P', 'Q', 'R', 'S']],
                       dtype=np.float64)
    base = pixels_to_unwrapped(base_px, M0, a_hat, A, u_axis, v_axis)
    manual_area = shoelace(base['s_clamped'], base['z_clamped'])
    print(f"\nRYAN BASELINE (his stored clicks, this file's geometry): "
          f"{manual_area:.2f} cm^2 "
          f"(error {abs(manual_area - GROUND_TRUTH_AREA) / GROUND_TRUTH_AREA * 100:.2f}%)")

    # --- Automated boundary --------------------------------------------------
    contour, strategy = segment_patch(img)
    if contour is None:
        print("\nSEGMENTATION FAILED: no strategy produced a plausible contour. "
              "See diagnostics above — do not trust any number past this point.")
        sys.exit(2)

    pts = contour.reshape(-1, 2).astype(np.float64)   # native order preserved
    auto = pixels_to_unwrapped(pts, M0, a_hat, A, u_axis, v_axis)
    area_raw = shoelace(auto['s_raw'], auto['z_raw'])
    area_clamped = shoelace(auto['s_clamped'], auto['z_clamped'])
    width = auto['s_raw'].max() - auto['s_raw'].min()
    height = auto['z_raw'].max() - auto['z_raw'].min()

    def err(a):
        return abs(a - GROUND_TRUTH_AREA) / GROUND_TRUTH_AREA * 100

    print("\n================ COMPARISON — Box II (ground truth 72.50 cm^2) ================")
    print(f"Boundary points used        : {auto['n_points']} "
          f"(rays missing cylinder: {auto['n_missed']})")
    print(f"Points outside axial limits : {auto['n_outside']} ({auto['pct_outside']:.1f}%)")
    print(f"Auto bounding w x h         : {width:.2f} x {height:.2f} cm "
          f"(actual {GROUND_TRUTH_W} x {GROUND_TRUTH_H})")
    print(f"AUTO  area (raw)            : {area_raw:7.2f} cm^2 | error {err(area_raw):.2f}%")
    print(f"AUTO  area (clamped)        : {area_clamped:7.2f} cm^2 | error {err(area_clamped):.2f}%")
    print(f"RYAN  manual (4 corners)    : {manual_area:7.2f} cm^2 | error {err(manual_area):.2f}%")
    print(f"GROUND TRUTH                : {GROUND_TRUTH_AREA:7.2f} cm^2")

    # --- Deliverable figures (Congress, Dec 7) --------------------------------
    os.makedirs('muse_outputs', exist_ok=True)
    overlay = img.copy()
    cv2.drawContours(overlay, [contour], -1, (0, 255, 0), 6)
    for lbl, (u, v) in RYAN_BASELINE_CORNERS.items():
        cv2.circle(overlay, (u, v), 18, (0, 0, 255), -1)
        cv2.putText(overlay, lbl, (u + 25, v - 25), cv2.FONT_HERSHEY_SIMPLEX,
                    3.0, (0, 0, 255), 6, cv2.LINE_AA)
    cv2.imwrite('muse_outputs/box2_contour_overlay.png', overlay)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, (s, z, t) in zip(axes, [
            (auto['s_raw'], auto['z_raw'], 'Unwrapped contour — RAW'),
            (auto['s_clamped'], auto['z_clamped'], 'Unwrapped contour — CLAMPED (z in [0, 43.3])')]):
        poly = np.column_stack([np.append(s, s[0]), np.append(z, z[0])])
        ax.plot(poly[:, 0], poly[:, 1], 'b.-', ms=2)
        ax.fill(poly[:, 0], poly[:, 1], alpha=0.15)
        ax.set_title(t)
        ax.set_xlabel('s = R*theta (cm)')
        ax.set_ylabel('z (cm)')
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.set_aspect('equal')
    plt.tight_layout()
    plt.savefig('muse_outputs/box2_unwrapped_contour.png', dpi=200)
    plt.close()
    print("\nSaved: muse_outputs/box2_contour_overlay.png, "
          "muse_outputs/box2_unwrapped_contour.png")


if __name__ == '__main__':
    main()
