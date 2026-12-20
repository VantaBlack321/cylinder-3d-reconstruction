# Cylinder 3D Reconstruction

Reconstructing the 3D geometry of a cylindrical pipe surface — and measuring the area of a marked surface patch ("distress" region) on it — from a **single monocular 2D photograph**. No stereo pair, no depth sensor: the 3D pose of the cylinder is recovered from known calibration markers in the image, and any clicked point on the pipe is then mapped onto the 3D cylinder surface, unwrapped into flat 2D coordinates, and measured.

Undergraduate research in the group of **Dr. Surya S. C. Congress** at **Michigan State University**.

## How It Works

The pipeline is implemented end to end in `2D_coordinates_3D_coordinates.py`:

1. **Locked calibration markers.** Four markers (`m_0`–`m_3`), spaced 5.0 cm apart along the pipe, are pre-measured in the calibration photo and locked in the script, which keeps the camera matrix and cylinder pose fixed between runs. Each marker's viewing direction is recovered by solving `K⁻¹ · p` for its pixel coordinates and normalizing.

2. **Camera model.** A pinhole camera matrix `K` built from the photo's intrinsics (see the calibration caveat below): `fx = 3272.5`, `fy = 3389.7`, principal point `(cx, cy) = (1508, 2349)`, for a 3024 × 4032 image.

3. **Relative depth from SVD.** Because the four markers are equally spaced along a straight line on the surface, their depths satisfy second-difference constraints (`d₀ − 2d₁ + d₂ ≈ 0`, `d₁ − 2d₂ + d₃ ≈ 0`). Stacking these constraints into a matrix `B` and taking its SVD, the relative depths are the null-space vector (`Vt[-1]`), with the sign fixed so the depths are positive.

4. **Metric scale.** The relative depths are scaled to centimeters using the known 5.0 cm reference spacing between the first two markers, producing metric 3D surface points `M_0`–`M_3`.

5. **Cylinder axis and center.** The axis direction `a_hat` is estimated from `M_3 − M_0`. An inward surface normal at `M_0` is computed by projecting out the axis component, and walking inward from `M_0` by the known pipe radius (4.25 cm) gives a point `A` on the central axis.

6. **Patch corner input.** The user clicks the four corners of the surface patch (labeled **P → Q → R → S**, the "Box II" corners) in an OpenCV window with a live crosshair readout. Pressing ESC/q instead falls back to a stored baseline set of clicks.

7. **Ray–cylinder intersection.** Each clicked corner's viewing ray is intersected analytically with the cylinder (quadratic in the ray parameter; the nearest positive root is taken), yielding the corner's true 3D position on the curved surface.

8. **Unwrapping.** Each 3D corner is converted to cylindrical surface coordinates: axial depth `z` along the axis from `M_0` (clamped to the physical pipe length, 0–43.3 cm, with a warning if a corner falls outside), and circumferential arc length `s = R·θ`, where `θ` is measured in the plane perpendicular to the axis.

9. **Area via the Shoelace formula.** The four unwrapped `(s, z)` points are ordered around their centroid and the patch area is computed with the Shoelace formula. The script also reports the simpler width × height rectangle estimate for comparison.

## Validation Built Into the Script

The script checks itself at three levels on every run:

- **Calibration vs. independent validation.** The 5.0 cm spacing between `M_0` and `M_1` is the enforced scale baseline; the spacings `||M_2 − M_1||` and `||M_3 − M_2||` (target 5.00 cm each) and the total span `||M_3 − M_0||` (target 15.00 cm) are *not* used in the calibration and are printed as independent accuracy checks.
- **Known patch dimensions.** The baseline patch has measured ground-truth dimensions of 5.8 cm (width) × 12.5 cm (axial depth) = 72.5 cm². The script prints the reconstructed width, depth, rectangle area, and Shoelace area, each with its absolute and percentage error against ground truth.
- **Sensitivity sweep.** Corner R is perturbed by ±1, ±2, and ±5 pixels in `u` and `v`, and the resulting area error is tabulated, showing how much a small clicking error moves the final measurement.
- **Repeatability test.** An optional second interactive session collects 5 independent re-clickings of all four corners (20 clicks) and reports the mean reconstructed area, its standard deviation, and the percentage error of the mean.

> **A note on reported numbers:** the script computes and prints these errors at runtime; no output log from a validation run is stored in this repository, so this README describes the validation method and ground truth rather than quoting a specific error percentage.

## Results

**Reconstructed 3D pose** — camera origin, estimated cylinder axis, calibration markers, and the reconstructed patch corners:

![3D pose and reconstructed surface points](reconstructed_3d_pose.png)

**Unwrapped patch** — the curved surface patch flattened into `(s, z)` coordinates, with the 5 cm axis markers for reference:

![Unwrapped cylindrical surface patch](unwrapped_patch.png)

## Requirements

- Python 3
- `opencv-python`
- `numpy`
- `matplotlib`

Install with:

```bash
pip install -r requirements.txt
```

## How to Run

```bash
python 2D_coordinates_3D_coordinates.py
```

The script loads its input photo from a hardcoded path — `~/Downloads/cylinder-3d-reconstruction/IMG_2667.JPG`, falling back to `~/Downloads/IMG_2667.JPG` — so the photo must be placed there first. It then opens an interactive OpenCV window: click the four patch corners in order (P → Q → R → S), or press ESC/q to use the stored baseline clicks. After the reconstruction and sensitivity sweep, a second window offers the optional 5-trial repeatability test (ESC/q skips it). Figures are saved to the current working directory as `unwrapped_patch.png` and `reconstructed_3d_pose.png`, and all measurements are printed to the console.

## Calibration Caveat

The camera intrinsics, the locked marker pixel coordinates, and the fallback baseline clicks in the script are **specific to the one calibration photo** (`IMG_2667.JPG`, which is not included in this repository). The pipeline is a per-photo calibrated method, not a general-purpose tool: running it on a different photograph requires re-measuring the marker positions and intrinsics for that image first.

## Repository Contents

| File | Description |
| --- | --- |
| `2D_coordinates_3D_coordinates.py` | The full pipeline: calibration, SVD depth recovery, ray–cylinder intersection, unwrapping, validation, and plotting |
| `reconstructed_3d_pose.png` | 3D visualization of the estimated pose and reconstructed points |
| `unwrapped_patch.png` | The measured patch in unwrapped `(s, z)` surface coordinates |
| `requirements.txt` | Python dependencies |
