# CAD vs LiDAR — Lite QC Tool

Compare a CAD model against a real-world LiDAR scan to find where the physical object deviates from the design. Every scan point gets coloured **green**, **yellow**, or **red** based on how far it is from the CAD surface.

---

## What it does in one sentence

> Load a CAD file + a LiDAR scan → line them up → measure how far apart each point is → show you where the defects are.

---

## Install

```bash
pip install open3d numpy scipy matplotlib pandas
```

---

## Run it

```bash
python cad_lidar_lite.py model.obj scan.ply
```

Common options:

| Flag              | What it does                                                   |
| ----------------- | -------------------------------------------------------------- |
| `--rescale-equal` | CAD is in mm, scan is in metres? This fixes that automatically |
| `--no-viz`        | Skip the 3D viewer (just save the files)                       |
| `--no-csv`        | Skip saving the CSV                                            |
| `--voxel 2.0`     | Override the auto voxel size (see below)                       |

---

## Output files

All saved to `output_lite/` by default:

| File                   | What's in it                                                                |
| ---------------------- | --------------------------------------------------------------------------- |
| `report.txt`           | Numbers: mean deviation, % OK/warn/critical, the alignment matrix           |
| `deviation_report.png` | Three charts: histogram, pie chart, top-down heatmap                        |
| `aligned_colored.ply`  | The aligned scan cloud coloured by deviation — open in MeshLab/CloudCompare |
| `deviations.csv`       | One row per scan point: x, y, z, deviation_mm, status                       |

---

## Colour key (viewer + PLY)

| Colour | Meaning                        | Default threshold |
| ------ | ------------------------------ | ----------------- |
| Green  | Within tolerance — good        | ≤ 0.5 mm          |
| Yellow | Minor deviation — worth noting | 0.5 – 1.5 mm      |
| Red    | Critical deviation — defect    | > 1.5 mm          |

Change thresholds with `--tol-ok`, `--tol-warn`, `--tol-crit`.

---

## Pipeline overview

```
Load CAD + Scan
      ↓
 (Optional) Rescale scan to match CAD units
      ↓
 Voxel downsample  →  cap to max points
      ↓
 FPFH + RANSAC  (coarse global alignment)
      ↓
 Multi-scale ICP  (fine alignment: wide → medium → tight)
      ↓
 Point-to-mesh distance  (how far is each scan point from the CAD surface?)
      ↓
 Save report, plots, CSV, coloured PLY
      ↓
 Open3D viewer  (wireframe CAD + coloured deviation cloud)
```

---

## Function-by-function explanation

### Configuration

#### `make_cfg(args)`

Takes all the command-line arguments and packs them into a single dictionary called `cfg`. Every other function reads settings from this dict instead of from global variables, which makes it easy to change one thing and have it flow through the whole pipeline.

---

### Helpers

#### `log(msg)`

Prints a message to the terminal with a timestamp (`[14:32:01] Downsampling…`). Used everywhere so you can see exactly when each step starts and how long it takes.

#### `cap_pcd(pcd, n)`

If a point cloud has more than `n` points, randomly throws away the excess. ICP alignment gets very slow with millions of points and doesn't get more accurate — so we cap at 20,000 by default. Uses a fixed random seed (`0`) so you get the same result every run.

#### `add_normals(pcd, radius)`

A **normal** is an arrow pointing straight out of a surface at a given point. ICP needs normals to understand which way a surface is facing so it can slide points along the surface rather than just toward each other. This function estimates a normal for each point by looking at its neighbours within `radius` distance, then makes all normals consistently face the same direction.

#### `bbox_diagonal(pcd_or_mesh)`

Measures the diagonal of the object's bounding box — the straight-line distance from the smallest corner to the largest corner. Used as a reference "size" of the object so that all distances and thresholds automatically scale with the model, whether it's a tiny bolt or a full car body.

---

### Rescaling

#### `rescale_scan_to_cad(scan_pcd, cad_mesh)`

CAD files are often in millimetres while LiDAR scans are in metres — so the scan looks 1000× smaller than the CAD. This function measures both bounding box diagonals, computes the ratio, and stretches the scan around its own centre until it matches the CAD size. Activated with `--rescale-equal`.

---

### Coarse Alignment — FPFH + RANSAC

The goal of coarse alignment is to get the scan roughly on top of the CAD before fine-tuning begins. This is the hardest step and where the original code was failing.

#### `compute_fpfh(pcd, voxel_size)`

**FPFH** stands for Fast Point Feature Histograms. For each point it looks at how the surface curves in the surrounding neighbourhood and summarises that into a 33-number fingerprint. Points on a flat wall get a different fingerprint than points on a sharp edge or a curved fender. This function first downsamples the cloud to spread keypoints out, estimates normals, then computes the fingerprint for each keypoint.

#### `fpfh_ransac_align(src_pcd, tgt_pcd, cad_diag)`

Takes the fingerprints from both clouds and tries to match them up. If a point on the scan has a fingerprint that looks like a point on the CAD, they probably correspond to the same physical location. **RANSAC** (Random Sample Consensus) randomly picks groups of 4 matched pairs, computes a rotation+translation that would line them up, then counts how many _other_ pairs also fit that transformation. It repeats millions of times and keeps the best answer. This is far more robust than PCA because it doesn't care about shape symmetry — it works on local surface texture. Falls back to `pca_coarse_align` if something goes wrong.

#### `pca_axes(pts)` and `pca_coarse_align(src_pts, tgt_pts)`

The PCA fallback. **PCA** (Principal Component Analysis) finds the three main directions a cloud of points is spread along — think of it as finding the longest axis, then the widest, then the thinnest. The idea is to align those axes between the two clouds. The problem is that PCA axes have no inherent direction (they could point either way), so the code tries all 8 possible sign combinations and picks the one where the two clouds are closest. This works on asymmetric objects but fails on symmetric ones like cars, which is why FPFH is used first.

---

### Loading

#### `load_cad(path, cfg)`

Reads the CAD file (`.obj`, `.stl`, or `.ply`) as a triangle mesh. Then:

1. Cleans it up — removes duplicate vertices, duplicate triangles, and degenerate faces (triangles with zero area that confuse the distance measurement).
2. Samples 50,000 points evenly across the surface using **Poisson disk sampling** — this is like scattering seeds so no two points are too close together, giving uniform coverage. This point cloud is used during alignment. The original mesh is kept for the distance measurement step.

#### `load_scan(path, cfg)`

Reads the LiDAR scan (`.ply`, `.pcd`, or `.xyz`) directly as a point cloud. No sampling needed — it already is a point cloud.

---

### Fine Alignment — ICP

#### `align(scan_pcd, cad_pcd, cfg)`

This is the main alignment orchestrator. It runs three sub-steps:

**1. Voxel downsampling** — divides space into a 3D grid of small cubes (voxels) and replaces all points inside each cube with their average. This thins out dense clusters without losing the shape, and makes the next steps fast.

**2. FPFH + RANSAC coarse alignment** — described above. Gets the scan roughly in the right place.

**3. Multi-scale ICP** — **ICP** (Iterative Closest Point) is a loop: find the nearest CAD point for each scan point, compute the rotation+translation that minimises the total distance, move the scan, repeat. It's very accurate but only works if the two clouds are already close — it can't fix a 180° rotation. So we run it three times with decreasing search distances:

- Wide pass (20% of object size) — fixes any remaining large offset from FPFH
- Medium pass (8%) — pulls into rough surface alignment
- Tight pass (3%) — fine millimetre-level alignment

Each pass uses **Point-to-Plane ICP** — instead of minimising the distance to the nearest _point_, it minimises the distance to the nearest _surface plane_ estimated from that point's normal. This lets points slide along flat surfaces rather than getting stuck, which converges much faster.

---

### Deviation Measurement

#### `compute_deviations(scan_pcd, cad_mesh, T, cfg)`

This is where the actual quality check happens.

1. Applies the final alignment transform `T` to move the scan into the same coordinate space as the CAD.
2. For every scan point, asks: _how far is this from the nearest point on the CAD surface?_

The key improvement over the old code: it uses **`RaycastingScene.compute_distance()`** which measures distance to the nearest point on any _triangle_, not just to mesh vertices. On a flat panel with few vertices but many triangles, vertex-only distance is wrong — raycasting gets the true surface distance.

Processing is done in chunks of 50,000 points at a time to avoid running out of memory.

3. Every distance is labelled OK / WARNING / CRITICAL based on the tolerance thresholds.
4. Statistics are computed: min, max, mean, median, standard deviation, 95th percentile, 99th percentile.

---

### Output Functions

#### `save_report(T, fitness, rmse, stats, cfg)`

Writes a plain text summary to `report.txt`. Includes the ICP quality scores (fitness = fraction of points that found a match; RMSE = average error of those matches), all the deviation statistics, and the 4×4 transformation matrix that was applied to the scan.

#### `save_plots(pts, dists, ok, warn, crit, stats, cfg)`

Saves a three-panel dark-themed chart to `deviation_report.png`:

- **Histogram** — distribution of all deviation values with coloured bands showing the tolerance zones and dotted lines at mean/median/P95.
- **Pie chart** — what percentage of points are OK vs warning vs critical.
- **XY heatmap** — top-down scatter plot of all scan points coloured by deviation. Lets you see _where_ on the object the defects are concentrated.

#### `save_csv(pts, dists, ok, warn, cfg)`

Saves every scan point with its x/y/z coordinates, deviation distance, and status label to a CSV. Useful for loading into Excel, CloudCompare, or any custom analysis.

#### `save_colored_ply(pts, dists, cfg)`

Saves the aligned scan as a `.ply` file where each point's colour encodes its deviation — red/yellow/green using the same `RdYlGn_r` colour map. Can be opened in MeshLab or CloudCompare for interactive inspection.

---

### Visualisation

#### `build_colored_pcd(pts, dists, cfg)`

Helper that converts the raw numpy arrays (points + distances) into an Open3D point cloud object with colours applied, ready to hand to the viewer.

#### `make_cad_wireframe(mesh)`

Extracts every unique edge from the mesh's triangles and builds a **LineSet** — a collection of lines with no filled faces. Because lines have no fill, the deviation cloud behind them is always visible. Duplicate edges (shared between two triangles) are deduplicated so the wireframe isn't twice as dense as it needs to be.

#### `make_cad_ghost(mesh)`

Samples 8,000 points uniformly from the CAD surface and paints them pale blue. These provide surface-shape context on curved areas where the wireframe edges are spread far apart. They're sparse enough not to hide anything.

#### `open3d_viz(pts, dists, cad_mesh, cfg, stats)`

Opens the interactive 3D window. Adds four things to the scene:

1. The deviation cloud (green/yellow/red) — added first so it renders on top
2. The wireframe cage — pale blue edge skeleton of the CAD
3. The ghost cloud — pale blue sparse dots for curved surface context
4. A coordinate frame — small red/green/blue axes showing X/Y/Z directions

The window title shows a live summary of the stats. Open3D's legacy Visualizer can't do real alpha/transparency on solid meshes, so the wireframe+ghost approach is used instead — it gives the same visual result without needing any transparency support.

#### `main()`

Entry point. Parses command-line arguments, creates the output directory, then calls all the above functions in order: load → (rescale) → align → compute deviations → save → visualise.

---

## Tuning tips

**"Almost everything is red" (alignment failed)**
Try `--rescale-equal` first. If the scan and CAD are in different units, nothing will align. If that doesn't help, try `--voxel 0.5` (smaller model) or `--voxel 10.0` (larger model).

**"ICP fitness is low (< 0.3)"**
The tool will print a warning. Usually a unit mismatch or the voxel size being too large, which discards too many points.

**"It's slow"**
Lower `--max-pts` (default 20,000) or raise `--voxel`. The FPFH+RANSAC step scales with the number of keypoints — a coarser voxel means fewer keypoints and a faster (but slightly less accurate) coarse alignment.

**"The heatmap looks smeared"**
Raise `--cad-pts` (default 50,000). More CAD surface samples mean the alignment cloud covers the surface more evenly, which ICP can grip better.
