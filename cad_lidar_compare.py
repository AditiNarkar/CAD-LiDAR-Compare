"""
CAD vs LiDAR Scan Comparison Tool
===================================
Manufacturing Quality Control — Defect Detection & Deviation Analysis

Pipeline:
  1. Load CAD (.obj) and LiDAR scan (.ply)
  2. Preprocess & normalize point clouds
  3. Feature-based coarse alignment (FPFH + RANSAC)
  4. Fine alignment via ICP (Iterative Closest Point)
  5. Deviation computation (point-to-mesh distances)
  6. Defect classification & reporting
  7. Interactive 3D visualization

Dependencies:
    pip install open3d numpy scipy matplotlib trimesh pandas tqdm
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict
from tqdm import tqdm

try:
    import open3d as o3d
except ImportError:
    sys.exit("[ERROR] open3d not found. Install: pip install open3d")

try:
    import trimesh
except ImportError:
    sys.exit("[ERROR] trimesh not found. Install: pip install trimesh")


# ─────────────────────────────────────────────
#  Configuration
# ─────────────────────────────────────────────

@dataclass
class Config:
    # --- Preprocessing ---
    voxel_size: float = 1.0          # mm — voxel downsampling resolution
    normal_radius_factor: float = 3.0 # × voxel_size
    normal_max_nn: int = 30

    # --- FPFH Feature Extraction ---
    fpfh_radius_factor: float = 5.0  # × voxel_size
    fpfh_max_nn: int = 100

    # --- RANSAC Coarse Alignment ---
    ransac_distance_factor: float = 1.5   # × voxel_size
    ransac_max_iter: int = 4_000_000
    ransac_confidence: float = 0.999
    ransac_edge_length: float = 0.9

    # --- ICP Fine Alignment ---
    icp_distance_factor: float = 0.4      # × voxel_size
    icp_max_iter: int = 200
    icp_relative_fitness: float = 1e-7
    icp_relative_rmse: float = 1e-7

    # --- Deviation Thresholds (mm) ---
    tolerance_ok: float = 0.5        # green  — within tolerance
    tolerance_warn: float = 1.5      # yellow — minor deviation
    tolerance_critical: float = 3.0  # red    — critical defect

    # --- Sampling ---
    scan_points_target: int = 200_000   # downsample scan to this count
    cad_sample_points: int = 200_000    # points sampled from CAD mesh

    # --- Output ---
    output_dir: str = "output_comparison"
    save_aligned_clouds: bool = True
    save_report: bool = True


# ─────────────────────────────────────────────
#  Data Classes
# ─────────────────────────────────────────────

@dataclass
class AlignmentResult:
    transformation: np.ndarray          # 4×4 rigid transform
    fitness: float                       # ICP overlap score
    inlier_rmse: float                   # ICP RMSE
    ransac_fitness: float
    ransac_rmse: float
    elapsed_coarse: float               # seconds
    elapsed_fine: float

@dataclass
class DeviationResult:
    distances: np.ndarray               # per-point distance (mm)
    scan_points: np.ndarray             # Nx3 aligned scan points
    cad_points: np.ndarray              # Mx3 CAD surface points
    ok_mask: np.ndarray
    warn_mask: np.ndarray
    critical_mask: np.ndarray
    stats: Dict[str, float] = field(default_factory=dict)


# ─────────────────────────────────────────────
#  Utility helpers
# ─────────────────────────────────────────────

def banner(msg: str, width: int = 70):
    print("\n" + "═" * width)
    pad = (width - len(msg) - 2) // 2
    print("║" + " " * pad + msg + " " * (width - pad - len(msg) - 2) + "║")
    print("═" * width)


def log(msg: str):
    ts = time.strftime("%H:%M:%S")
    print(f"  [{ts}] {msg}")


# ─────────────────────────────────────────────
#  Loading
# ─────────────────────────────────────────────

def load_cad(path: str, cfg: Config) -> Tuple[o3d.geometry.TriangleMesh,
                                               o3d.geometry.PointCloud]:
    """Load .obj CAD model → mesh + sampled point cloud."""
    log(f"Loading CAD model: {path}")
    mesh = o3d.io.read_triangle_mesh(path)
    if not mesh.has_triangles():
        raise ValueError(f"CAD file has no triangles: {path}")

    mesh.compute_vertex_normals()
    mesh.compute_triangle_normals()

    # Uniformly sample surface
    pcd = mesh.sample_points_poisson_disk(
        number_of_points=cfg.cad_sample_points,
        init_factor=5
    )
    log(f"  CAD mesh: {len(mesh.vertices):,} vertices, "
        f"{len(mesh.triangles):,} triangles")
    log(f"  CAD cloud: {len(pcd.points):,} points sampled")
    return mesh, pcd


def load_scan(path: str, cfg: Config) -> o3d.geometry.PointCloud:
    """Load .ply LiDAR scan."""
    log(f"Loading LiDAR scan: {path}")
    pcd = o3d.io.read_point_cloud(path)
    if len(pcd.points) == 0:
        raise ValueError(f"LiDAR file is empty or unreadable: {path}")

    log(f"  Scan raw: {len(pcd.points):,} points")
    return pcd


# ─────────────────────────────────────────────
#  Preprocessing
# ─────────────────────────────────────────────

def preprocess(pcd: o3d.geometry.PointCloud,
               cfg: Config,
               label: str = "") -> Tuple[o3d.geometry.PointCloud,
                                          o3d.pipelines.registration.Feature, float]:
    """Downsample, estimate normals, compute FPFH features. Returns (pcd, fpfh, feat_radius)."""
    vox = cfg.voxel_size
    log(f"  [{label}] Voxel downsampling at {vox} mm …")
    down = pcd.voxel_down_sample(vox)
    n_after = len(down.points)
    log(f"  [{label}] -> {n_after:,} points after voxel downsampling")

    # Hard cap via random subsample — guarantees we hit the target count
    MAX_ALIGN_POINTS = 50_000
    if n_after > MAX_ALIGN_POINTS:
        log(f"  [{label}] Capping to {MAX_ALIGN_POINTS:,} pts via random subsample …")
        idx = np.random.choice(n_after, MAX_ALIGN_POINTS, replace=False)
        pts_cap = np.asarray(down.points)[idx]
        down = o3d.geometry.PointCloud()
        down.points = o3d.utility.Vector3dVector(pts_cap)
        log(f"  [{label}] -> {len(down.points):,} points after cap")

    # Auto feature radius: 5% of bounding-box diagonal, at least 3x voxel_size
    pts_np = np.asarray(down.points)
    bb_diag = float(np.linalg.norm(pts_np.max(axis=0) - pts_np.min(axis=0)))
    feat_radius = max(bb_diag * 0.05, vox * 3.0)
    log(f"  [{label}] Feature radius: {feat_radius:.2f} mm  (bb_diag={bb_diag:.1f} mm)")

    log(f"  [{label}] Estimating normals …")
    down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=feat_radius * 0.5, max_nn=30)
    )
    center = pts_np.mean(axis=0)
    down.orient_normals_towards_camera_location(
        camera_location=center + np.array([0.0, 0.0, bb_diag])
    )

    log(f"  [{label}] Computing FPFH features …")
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=feat_radius, max_nn=100)
    )
    log(f"  [{label}] Preprocess done — {len(down.points):,} pts, feat_radius={feat_radius:.2f} mm")
    return down, fpfh, feat_radius


# ─────────────────────────────────────────────
#  Coarse Alignment — RANSAC + FPFH
# ─────────────────────────────────────────────

def coarse_align(src_down: o3d.geometry.PointCloud,
                 tgt_down: o3d.geometry.PointCloud,
                 src_fpfh: o3d.pipelines.registration.Feature,
                 tgt_fpfh: o3d.pipelines.registration.Feature,
                 cfg: Config,
                 feat_radius: float = 0.0) -> Tuple[np.ndarray, float, float]:
    """
    RANSAC-based global registration using FPFH descriptors.
    Source = scan (to be moved), Target = CAD.
    Returns (4×4 transform, fitness, rmse).
    """
    log("  Running RANSAC global registration …")
    dist = feat_radius * 1.5 if feat_radius > 0 else cfg.voxel_size * cfg.ransac_distance_factor

    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        src_down, tgt_down, src_fpfh, tgt_fpfh,
        mutual_filter=True,
        max_correspondence_distance=dist,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=4,
        checkers=[
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(cfg.ransac_edge_length),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(dist),
        ],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(
            cfg.ransac_max_iter, cfg.ransac_confidence
        )
    )
    log(f"  RANSAC → fitness={result.fitness:.4f}, RMSE={result.inlier_rmse:.4f}")
    return result.transformation, result.fitness, result.inlier_rmse


# ─────────────────────────────────────────────
#  Fine Alignment — Point-to-Plane ICP
# ─────────────────────────────────────────────

def fine_align(src: o3d.geometry.PointCloud,
               tgt: o3d.geometry.PointCloud,
               init_transform: np.ndarray,
               cfg: Config,
               feat_radius: float = 0.0) -> Tuple[np.ndarray, float, float]:
    """
    Point-to-plane ICP refinement.
    Returns (4×4 transform, fitness, rmse).
    """
    log("  Running Point-to-Plane ICP …")
    dist = feat_radius * 0.3 if feat_radius > 0 else cfg.voxel_size * cfg.icp_distance_factor

    result = o3d.pipelines.registration.registration_icp(
        src, tgt,
        max_correspondence_distance=dist,
        init=init_transform,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(
            relative_fitness=cfg.icp_relative_fitness,
            relative_rmse=cfg.icp_relative_rmse,
            max_iteration=cfg.icp_max_iter
        )
    )
    log(f"  ICP    → fitness={result.fitness:.4f}, RMSE={result.inlier_rmse:.4f}")
    return result.transformation, result.fitness, result.inlier_rmse


# ─────────────────────────────────────────────
#  Full Alignment Pipeline
# ─────────────────────────────────────────────

def align_clouds(scan_pcd: o3d.geometry.PointCloud,
                 cad_pcd: o3d.geometry.PointCloud,
                 cfg: Config) -> AlignmentResult:
    banner("ALIGNMENT PIPELINE")

    # ---- Preprocess both ----
    log("Preprocessing scan …")
    scan_down, scan_fpfh, scan_fr = preprocess(scan_pcd, cfg, "SCAN")
    log("Preprocessing CAD …")
    cad_down, cad_fpfh, cad_fr   = preprocess(cad_pcd,  cfg, "CAD ")

    # Use the larger feature radius so correspondence distances are meaningful
    feat_radius = max(scan_fr, cad_fr)
    log(f"  RANSAC correspondence distance: {feat_radius:.2f} mm")

    # ---- Coarse ----
    t0 = time.time()
    ransac_T, ransac_fit, ransac_rmse = coarse_align(
        scan_down, cad_down, scan_fpfh, cad_fpfh, cfg, feat_radius
    )
    t_coarse = time.time() - t0

    # ---- Fine ----
    t1 = time.time()
    icp_T, icp_fit, icp_rmse = fine_align(
        scan_down, cad_down, ransac_T, cfg, feat_radius
    )
    t_fine = time.time() - t1

    log(f"  Coarse alignment: {t_coarse:.1f}s | Fine alignment: {t_fine:.1f}s")

    return AlignmentResult(
        transformation=icp_T,
        fitness=icp_fit,
        inlier_rmse=icp_rmse,
        ransac_fitness=ransac_fit,
        ransac_rmse=ransac_rmse,
        elapsed_coarse=t_coarse,
        elapsed_fine=t_fine,
    )


# ─────────────────────────────────────────────
#  Deviation Analysis
# ─────────────────────────────────────────────

def compute_deviations(scan_pcd: o3d.geometry.PointCloud,
                       cad_mesh: o3d.geometry.TriangleMesh,
                       transform: np.ndarray,
                       cfg: Config) -> DeviationResult:
    banner("DEVIATION ANALYSIS")

    # Apply final transform to scan
    aligned_scan = scan_pcd.transform(transform)
    pts = np.asarray(aligned_scan.points)
    log(f"  Aligned scan: {len(pts):,} points")

    # Point-to-mesh distances using trimesh for accuracy
    log("  Computing point-to-mesh distances (trimesh) …")
    import trimesh
    vertices = np.asarray(cad_mesh.vertices)
    faces    = np.asarray(cad_mesh.triangles)
    tm = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    # Batch proximity query — process in chunks to avoid memory overflow on 7M pts
    CHUNK = 200_000
    n_pts = len(pts)
    distances = np.empty(n_pts, dtype=np.float64)
    log(f"  Processing {n_pts:,} pts in chunks of {CHUNK:,} …")
    for start in range(0, n_pts, CHUNK):
        end = min(start + CHUNK, n_pts)
        _, distances[start:end], _ = trimesh.proximity.closest_point(tm, pts[start:end])
        pct = (end / n_pts) * 100
        print(f"\r    {pct:5.1f}% ({end:,}/{n_pts:,})", end="", flush=True)
    print()
    log(f"  Distance stats: min={distances.min():.3f} mm, "
        f"max={distances.max():.3f} mm, "
        f"mean={distances.mean():.3f} mm")

    ok       = distances <= cfg.tolerance_ok
    warn     = (distances > cfg.tolerance_ok) & (distances <= cfg.tolerance_warn)
    critical = distances > cfg.tolerance_warn   # catch both warn & critical for mask

    stats = {
        "min_mm":         float(distances.min()),
        "max_mm":         float(distances.max()),
        "mean_mm":        float(distances.mean()),
        "median_mm":      float(np.median(distances)),
        "std_mm":         float(distances.std()),
        "p95_mm":         float(np.percentile(distances, 95)),
        "p99_mm":         float(np.percentile(distances, 99)),
        "pct_ok":         float(ok.sum() / len(distances) * 100),
        "pct_warn":       float(warn.sum() / len(distances) * 100),
        "pct_critical":   float((distances > cfg.tolerance_warn).sum() / len(distances) * 100),
        "n_total":        int(len(distances)),
        "n_ok":           int(ok.sum()),
        "n_warn":         int(warn.sum()),
        "n_critical":     int((distances > cfg.tolerance_warn).sum()),
    }

    return DeviationResult(
        distances=distances,
        scan_points=pts,
        cad_points=np.asarray(cad_mesh.vertices),
        ok_mask=ok,
        warn_mask=warn,
        critical_mask=distances > cfg.tolerance_warn,
        stats=stats,
    )


# ─────────────────────────────────────────────
#  Visualization
# ─────────────────────────────────────────────

def colorize_deviation(dev: DeviationResult,
                       cfg: Config) -> o3d.geometry.PointCloud:
    """Return a point cloud colored by deviation magnitude."""
    pts = dev.scan_points
    d   = dev.distances

    colors = np.zeros((len(pts), 3))

    # Green → Yellow → Red colormap
    norm_d = np.clip(d / cfg.tolerance_critical, 0, 1)
    cmap = matplotlib.colormaps["RdYlGn_r"]
    rgb = cmap(norm_d)[:, :3]
    colors = rgb

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd


def plot_deviation_histogram(dev: DeviationResult,
                              cfg: Config,
                              out_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5),
                             facecolor="#0d0d0d")
    fig.suptitle("Deviation Analysis — Manufacturing QC",
                 color="white", fontsize=14, fontweight="bold")

    d = dev.distances
    s = dev.stats

    # ── Histogram ──
    ax = axes[0]
    ax.set_facecolor("#111")
    bins = np.linspace(0, min(d.max(), cfg.tolerance_critical * 2), 80)
    ax.axvspan(0, cfg.tolerance_ok,    alpha=0.12, color="#00ff88")
    ax.axvspan(cfg.tolerance_ok,  cfg.tolerance_warn,    alpha=0.12, color="#ffcc00")
    ax.axvspan(cfg.tolerance_warn, bins[-1], alpha=0.12, color="#ff4444")

    ax.hist(d, bins=bins, color="#4db8ff", edgecolor="none", alpha=0.85)
    ax.axvline(s["mean_mm"],   color="#ffffff", lw=1.5, ls="--", label=f"Mean {s['mean_mm']:.2f} mm")
    ax.axvline(s["median_mm"], color="#aaffaa", lw=1.5, ls=":",  label=f"Median {s['median_mm']:.2f} mm")
    ax.axvline(s["p95_mm"],    color="#ffaaaa", lw=1.5, ls="-.", label=f"P95 {s['p95_mm']:.2f} mm")
    ax.set_xlabel("Deviation (mm)", color="white")
    ax.set_ylabel("Point Count",    color="white")
    ax.set_title("Deviation Histogram", color="#aaaaaa")
    ax.tick_params(colors="gray")
    for sp in ax.spines.values(): sp.set_color("#333")
    legend = ax.legend(facecolor="#1a1a1a", labelcolor="white", framealpha=0.8)

    # ── Pie ──
    ax2 = axes[1]
    ax2.set_facecolor("#111")
    pct = [s["pct_ok"], s["pct_warn"], s["pct_critical"]]
    labels = [
        f"OK  ≤{cfg.tolerance_ok} mm\n{pct[0]:.1f}%",
        f"Warn ≤{cfg.tolerance_warn} mm\n{pct[1]:.1f}%",
        f"Critical >{cfg.tolerance_warn} mm\n{pct[2]:.1f}%",
    ]
    colors_pie = ["#00cc66", "#ffcc00", "#ff3333"]
    wedges, texts = ax2.pie(
        [max(p, 1e-6) for p in pct],
        labels=None,
        colors=colors_pie,
        startangle=90,
        wedgeprops=dict(linewidth=2, edgecolor="#0d0d0d"),
    )
    ax2.legend(wedges, labels, loc="lower center",
               facecolor="#1a1a1a", labelcolor="white",
               bbox_to_anchor=(0.5, -0.08), ncol=1)
    ax2.set_title("Defect Distribution", color="#aaaaaa")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    log(f"  Histogram saved → {out_path}")


def plot_deviation_heatmap_2d(dev: DeviationResult,
                               cfg: Config,
                               out_path: str):
    """Top-down scatter heatmap of deviations."""
    pts = dev.scan_points
    d   = dev.distances

    fig, ax = plt.subplots(figsize=(10, 8), facecolor="#0d0d0d")
    ax.set_facecolor("#0d0d0d")

    sc = ax.scatter(pts[:, 0], pts[:, 1],
                    c=d, cmap="RdYlGn_r",
                    vmin=0, vmax=cfg.tolerance_critical,
                    s=1.0, alpha=0.6, linewidths=0)

    cbar = plt.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Deviation (mm)", color="white")
    cbar.ax.yaxis.set_tick_params(color="gray")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="gray")

    ax.axhline(0, color="#333", lw=0.5)
    ax.axvline(0, color="#333", lw=0.5)
    ax.set_title("Top-Down Deviation Heatmap (XY Projection)",
                 color="white", fontsize=12)
    ax.set_xlabel("X (mm)", color="gray")
    ax.set_ylabel("Y (mm)", color="gray")
    ax.tick_params(colors="gray")
    for sp in ax.spines.values(): sp.set_color("#333")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    log(f"  Heatmap saved → {out_path}")


def open3d_visualization(cad_mesh: o3d.geometry.TriangleMesh,
                          colored_scan: o3d.geometry.PointCloud,
                          cad_pcd: o3d.geometry.PointCloud):
    """Launch Open3D interactive 3D viewer."""
    banner("3D VISUALIZATION  (press Q to quit)")

    # CAD as light grey wireframe-like mesh
    cad_mesh.paint_uniform_color([0.7, 0.7, 0.75])

    # CAD point cloud in light blue
    cad_pcd.paint_uniform_color([0.5, 0.7, 1.0])

    coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=50)

    o3d.visualization.draw_geometries(
        [cad_mesh, colored_scan, coord],
        window_name="CAD vs LiDAR — Defect Heatmap",
        width=1280, height=800,
        point_show_normal=False,
    )


# ─────────────────────────────────────────────
#  Report
# ─────────────────────────────────────────────

def save_report(align: AlignmentResult,
                dev: DeviationResult,
                cfg: Config,
                out_path: str):
    s = dev.stats

    lines = [
        "=" * 68,
        "  CAD vs LiDAR — Manufacturing QC Report",
        "=" * 68,
        "",
        "── ALIGNMENT ───────────────────────────────────────────────────",
        f"  RANSAC Fitness  : {align.ransac_fitness:.4f}",
        f"  RANSAC RMSE     : {align.ransac_rmse:.4f} mm",
        f"  ICP   Fitness   : {align.fitness:.4f}",
        f"  ICP   RMSE      : {align.inlier_rmse:.4f} mm",
        f"  Time (coarse)   : {align.elapsed_coarse:.1f} s",
        f"  Time (fine)     : {align.elapsed_fine:.1f} s",
        "",
        "── DEVIATION STATISTICS ────────────────────────────────────────",
        f"  Total points    : {s['n_total']:,}",
        f"  Min deviation   : {s['min_mm']:.3f} mm",
        f"  Max deviation   : {s['max_mm']:.3f} mm",
        f"  Mean deviation  : {s['mean_mm']:.3f} mm",
        f"  Median deviation: {s['median_mm']:.3f} mm",
        f"  Std deviation   : {s['std_mm']:.3f} mm",
        f"  95th percentile : {s['p95_mm']:.3f} mm",
        f"  99th percentile : {s['p99_mm']:.3f} mm",
        "",
        "── DEFECT CLASSIFICATION ───────────────────────────────────────",
        f"  ✅  OK       (≤ {cfg.tolerance_ok} mm)  : "
            f"{s['n_ok']:,}  pts  ({s['pct_ok']:.1f}%)",
        f"  ⚠️   Warning  (≤ {cfg.tolerance_warn} mm)  : "
            f"{s['n_warn']:,}  pts  ({s['pct_warn']:.1f}%)",
        f"  🔴  Critical (> {cfg.tolerance_warn} mm)  : "
            f"{s['n_critical']:,}  pts  ({s['pct_critical']:.1f}%)",
        "",
        "── TOLERANCES USED ─────────────────────────────────────────────",
        f"  OK threshold    : {cfg.tolerance_ok} mm",
        f"  Warn threshold  : {cfg.tolerance_warn} mm",
        f"  Critical limit  : {cfg.tolerance_critical} mm",
        "",
        "── TRANSFORMATION MATRIX ───────────────────────────────────────",
    ]
    T = align.transformation
    for row in T:
        lines.append("  " + "  ".join(f"{v:+10.5f}" for v in row))
    lines += ["", "=" * 68]

    report = "\n".join(lines)
    print("\n" + report)

    with open(out_path, "w") as f:
        f.write(report)
    log(f"  Report saved → {out_path}")


def save_deviation_csv(dev: DeviationResult, out_path: str):
    df = pd.DataFrame({
        "x_mm":        dev.scan_points[:, 0],
        "y_mm":        dev.scan_points[:, 1],
        "z_mm":        dev.scan_points[:, 2],
        "deviation_mm": dev.distances,
        "status": np.where(dev.ok_mask, "OK",
                  np.where(dev.warn_mask, "WARNING", "CRITICAL")),
    })
    df.to_csv(out_path, index=False)
    log(f"  Deviation CSV saved → {out_path} ({len(df):,} rows)")


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="CAD (.obj) vs LiDAR (.ply) — Manufacturing Defect Detection"
    )
    parser.add_argument("cad",  help="Path to CAD model (.obj)")
    parser.add_argument("scan", help="Path to LiDAR scan (.ply)")
    parser.add_argument("--voxel-size",        type=float, default=1.0,
                        help="Voxel downsampling size in mm (default: 1.0)")
    parser.add_argument("--tol-ok",            type=float, default=0.5,
                        help="OK tolerance in mm (default: 0.5)")
    parser.add_argument("--tol-warn",          type=float, default=1.5,
                        help="Warning threshold in mm (default: 1.5)")
    parser.add_argument("--tol-critical",      type=float, default=3.0,
                        help="Critical threshold in mm (default: 3.0)")
    parser.add_argument("--no-viz",            action="store_true",
                        help="Skip interactive 3D visualization")
    parser.add_argument("--output-dir",        default="output_comparison",
                        help="Directory for output files")
    parser.add_argument("--cad-sample-points", type=int, default=200_000,
                        help="Points sampled from CAD surface (default: 200000)")
    args = parser.parse_args()

    # Build config
    cfg = Config(
        voxel_size          = args.voxel_size,
        tolerance_ok        = args.tol_ok,
        tolerance_warn      = args.tol_warn,
        tolerance_critical  = args.tol_critical,
        output_dir          = args.output_dir,
        cad_sample_points   = args.cad_sample_points,
    )

    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    banner("CAD vs LiDAR — Manufacturing QC System")
    print(f"  CAD  : {args.cad}")
    print(f"  Scan : {args.scan}")
    print(f"  Out  : {out.resolve()}\n")

    # ── Load ──
    banner("LOADING DATA")
    cad_mesh, cad_pcd = load_cad(args.cad, cfg)
    scan_pcd          = load_scan(args.scan, cfg)

    # ── Align ──
    align_result = align_clouds(scan_pcd, cad_pcd, cfg)

    # ── Deviations ──
    # Work on a fresh copy of the scan (transform mutates in-place)
    scan_copy = o3d.geometry.PointCloud(scan_pcd)
    dev_result = compute_deviations(scan_copy, cad_mesh,
                                    align_result.transformation, cfg)

    # ── Colorize ──
    banner("SAVING OUTPUTS")
    colored_pcd = colorize_deviation(dev_result, cfg)

    if cfg.save_aligned_clouds:
        aligned_path = str(out / "aligned_scan_colored.ply")
        o3d.io.write_point_cloud(aligned_path, colored_pcd)
        log(f"  Colored scan → {aligned_path}")

    # ── Plots ──
    plot_deviation_histogram(dev_result, cfg,
                              str(out / "deviation_histogram.png"))
    plot_deviation_heatmap_2d(dev_result, cfg,
                               str(out / "deviation_heatmap_2d.png"))

    # ── Report ──
    if cfg.save_report:
        save_report(align_result, dev_result, cfg,
                    str(out / "report.txt"))
        save_deviation_csv(dev_result, str(out / "deviations.csv"))

    # ── 3D Visualization ──
    if not args.no_viz:
        open3d_visualization(cad_mesh, colored_pcd, cad_pcd)

    banner("DONE")
    print(f"  All outputs saved to: {out.resolve()}\n")


if __name__ == "__main__":
    main()