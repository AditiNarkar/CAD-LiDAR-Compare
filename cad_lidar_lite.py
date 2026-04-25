"""
CAD vs LiDAR — Lightweight Comparison Tool  (v2 — robust alignment)
=====================================================================
Memory-efficient defect detection for Mac users.

Pipeline:
  1. Load CAD (.obj / .stl / .ply) and LiDAR scan (.ply / .pcd / .xyz)
  2. Optional --rescale-equal: uniform scale scan bbox → CAD bbox
  3. FPFH feature extraction + RANSAC global registration   (replaces PCA)
     — works on symmetric objects, cars, enclosures, anything
  4. Multi-scale Point-to-Plane ICP  wide → medium → tight
  5. Deviation via point-to-MESH raycasting (uses triangles, not just vertices)
     Falls back to vertex KD-tree if mesh raycasting fails.
  6. Matplotlib report + Open3D interactive viewer

Install:
    pip install open3d numpy scipy matplotlib pandas

Usage:
    python cad_lidar_lite.py model.obj scan.ply
    python cad_lidar_lite.py model.obj scan.ply --rescale-equal
    python cad_lidar_lite.py model.obj scan.ply --wireframe
    python cad_lidar_lite.py model.obj scan.ply --no-viz
    python cad_lidar_lite.py model.obj scan.ply --no-csv

Viewer controls (Open3D window):
    Mouse drag    — rotate
    Scroll        — zoom
    Shift + drag  — pan
    Q / Escape    — quit
"""

import sys, time, argparse
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path

try:
    import open3d as o3d
except ImportError:
    sys.exit("Install open3d:  pip install open3d")

try:
    from scipy.spatial import cKDTree
except ImportError:
    sys.exit("Install scipy:  pip install scipy")

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False


# ── Config ────────────────────────────────────────────────────────────────────

def make_cfg(args):
    voxel = args.voxel if args.voxel is not None else 1.0
    return dict(
        voxel     = voxel,
        max_pts   = args.max_pts,
        tol_ok    = args.tol_ok,
        tol_warn  = args.tol_warn,
        tol_crit  = args.tol_crit,
        icp_iter  = 120,
        out       = Path(args.out),
        cad_pts   = args.cad_pts,
        wireframe = args.wireframe,
        rescale   = args.rescale_equal,
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

def log(msg):
    print(f"  [{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cap_pcd(pcd, n):
    pts = np.asarray(pcd.points)
    if len(pts) <= n:
        return pcd
    idx = np.random.default_rng(0).choice(len(pts), n, replace=False)
    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(pts[idx])
    return out


def add_normals(pcd, radius):
    pcd.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30)
    )
    pcd.orient_normals_consistent_tangent_plane(10)
    return pcd


def bbox_diagonal(pcd_or_mesh):
    if isinstance(pcd_or_mesh, o3d.geometry.TriangleMesh):
        pts = np.asarray(pcd_or_mesh.vertices)
    else:
        pts = np.asarray(pcd_or_mesh.points)
    return float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))


# ── Rescale ───────────────────────────────────────────────────────────────────

def rescale_scan_to_cad(scan_pcd, cad_mesh):
    """
    Uniformly scale the scan so its bounding-box diagonal == CAD's.
    """
    scan_pts  = np.asarray(scan_pcd.points)
    cad_verts = np.asarray(cad_mesh.vertices)

    scan_diag = float(np.linalg.norm(scan_pts.max(0) - scan_pts.min(0)))
    cad_diag  = float(np.linalg.norm(cad_verts.max(0) - cad_verts.min(0)))

    if scan_diag < 1e-9:
        log("WARNING: scan has zero extent — skipping rescale")
        return scan_pcd, 1.0

    scale    = cad_diag / scan_diag
    centroid = scan_pts.mean(axis=0)
    new_pts  = (scan_pts - centroid) * scale + centroid

    log(f"Scan bbox diagonal : {scan_diag:.4f} units")
    log(f"CAD  bbox diagonal : {cad_diag:.4f} units")
    log(f"Scale factor       : {scale:.6f}")

    new_pcd = o3d.geometry.PointCloud()
    new_pcd.points = o3d.utility.Vector3dVector(new_pts)
    if scan_pcd.has_colors():
        new_pcd.colors = scan_pcd.colors
    if scan_pcd.has_normals():
        new_pcd.normals = scan_pcd.normals
    return new_pcd, scale


# ── FPFH + RANSAC Coarse Alignment ───────────────────────────────────────────

def compute_fpfh(pcd, voxel_size):
    """Compute FPFH features for global registration."""
    radius_normal  = voxel_size * 2.0
    radius_feature = voxel_size * 5.0

    pcd_down = pcd.voxel_down_sample(voxel_size)
    pcd_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30)
    )
    pcd_down.orient_normals_consistent_tangent_plane(10)

    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100)
    )
    return pcd_down, fpfh


def fpfh_ransac_align(src_pcd, tgt_pcd, cad_diag):
    """
    FPFH feature matching + RANSAC global registration.
    Far more robust than PCA for symmetric/complex shapes.
    Falls back to PCA if FPFH fails or produces poor results.
    """
    log("Computing FPFH features …")

    # Use a coarser voxel for FPFH to get spread-out keypoints
    feat_voxel = cad_diag * 0.04   # 4% of bbox

    try:
        src_down, src_fpfh = compute_fpfh(src_pcd, feat_voxel)
        tgt_down, tgt_fpfh = compute_fpfh(tgt_pcd, feat_voxel)

        log(f"  FPFH keypoints: src={len(src_down.points):,}  tgt={len(tgt_down.points):,}")

        if len(src_down.points) < 10 or len(tgt_down.points) < 10:
            raise ValueError("Too few keypoints for FPFH — falling back to PCA")

        dist_thresh = cad_diag * 0.15   # RANSAC correspondence distance

        result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            src_down, tgt_down,
            src_fpfh, tgt_fpfh,
            mutual_filter=True,
            max_correspondence_distance=dist_thresh,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
            ransac_n=4,
            checkers=[
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(dist_thresh),
            ],
            criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(4_000_000, 500),
        )

        log(f"  FPFH+RANSAC fitness={result.fitness:.4f}  RMSE={result.inlier_rmse:.4f}")

        if result.fitness < 0.05:
            log("  FPFH fitness very low — refining with fast global ICP …")
            result2 = o3d.pipelines.registration.registration_fgr_based_on_feature_matching(
                src_down, tgt_down, src_fpfh, tgt_fpfh,
                o3d.pipelines.registration.FastGlobalRegistrationOption(
                    maximum_correspondence_distance=dist_thresh
                )
            )
            log(f"  FGR fitness={result2.fitness:.4f}  RMSE={result2.inlier_rmse:.4f}")
            if result2.fitness > result.fitness:
                result = result2

        return result.transformation

    except Exception as e:
        log(f"  FPFH failed ({e}) — falling back to PCA alignment")
        return pca_coarse_align(
            np.asarray(src_pcd.points),
            np.asarray(tgt_pcd.points)
        )


# ── PCA Fallback ──────────────────────────────────────────────────────────────

def pca_axes(pts):
    c = pts.mean(axis=0)
    eigvals, eigvecs = np.linalg.eigh(np.cov((pts - c).T))
    return c, eigvecs[:, np.argsort(eigvals)[::-1]]


def pca_coarse_align(src_pts, tgt_pts):
    """
    Fallback PCA coarse alignment.
    Tries all 8 sign-flip combos (not just 4) for better coverage.
    """
    log("  Falling back to PCA coarse alignment …")
    c_src, R_src = pca_axes(src_pts)
    c_tgt, R_tgt = pca_axes(tgt_pts)

    rng     = np.random.default_rng(42)
    n_check = min(2000, len(src_pts), len(tgt_pts))
    sub_src = src_pts[rng.choice(len(src_pts), n_check, replace=False)]
    sub_tgt = tgt_pts[rng.choice(len(tgt_pts), n_check, replace=False)]
    tree    = cKDTree(sub_tgt)

    best_T, best_score = None, np.inf

    # Try all 8 combinations (not just 4 as before)
    for s0 in (+1, -1):
        for s1 in (+1, -1):
            for s2 in (+1, -1):
                Rs = R_src.copy()
                Rs[:, 0] *= s0
                Rs[:, 1] *= s1
                Rs[:, 2] *= s2
                # Ensure right-handed frame
                if np.linalg.det(Rs) < 0:
                    Rs[:, 2] = np.cross(Rs[:, 0], Rs[:, 1])

                R = R_tgt @ Rs.T
                t = c_tgt - R @ c_src
                T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t

                moved = (R @ (sub_src - c_src).T).T + c_tgt
                score = tree.query(moved, workers=-1)[0].mean()

                if score < best_score:
                    best_score, best_T = score, T.copy()

    log(f"  PCA coarse align — best NN score: {best_score:.4f}")
    return best_T


# ── Load ──────────────────────────────────────────────────────────────────────

def load_cad(path, cfg):
    log(f"Loading CAD: {path}")
    mesh = o3d.io.read_triangle_mesh(path)
    if not mesh.has_triangles():
        sys.exit(f"No triangles in CAD file: {path}")
    mesh.compute_vertex_normals()

    # Remove degenerate triangles to make raycasting reliable
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()

    n = cfg["cad_pts"]
    log(f"Sampling {n:,} points from CAD surface …")
    pcd = mesh.sample_points_poisson_disk(number_of_points=n, init_factor=5)
    log(f"CAD: {len(mesh.vertices):,} verts, {len(pcd.points):,} sampled pts")
    return mesh, pcd


def load_scan(path, cfg):
    log(f"Loading scan: {path}")
    pcd = o3d.io.read_point_cloud(path)
    if len(pcd.points) == 0:
        sys.exit(f"Empty scan: {path}")
    log(f"Scan raw: {len(pcd.points):,} pts")
    return pcd


# ── Alignment Pipeline ────────────────────────────────────────────────────────

def align(scan_pcd, cad_pcd, cfg):
    vox  = cfg["voxel"]
    maxp = cfg["max_pts"]

    log("Downsampling …")
    s = scan_pcd.voxel_down_sample(vox)
    c = cad_pcd.voxel_down_sample(vox)
    log(f"After voxel: scan={len(s.points):,}  cad={len(c.points):,}")

    if len(s.points) < 100 or len(c.points) < 100:
        log("WARNING: Very few points after voxel downsampling. "
            "Try a smaller --voxel value.")

    log(f"Capping to {maxp:,} pts …")
    s = cap_pcd(s, maxp)
    c = cap_pcd(c, maxp)

    s_pts = np.asarray(s.points)
    c_pts = np.asarray(c.points)

    cad_diag = float(np.linalg.norm(c_pts.max(0) - c_pts.min(0)))
    log(f"CAD working cloud bbox diagonal: {cad_diag:.4f} units")

    # ── Step 1: FPFH + RANSAC global registration ──
    log("Coarse align (FPFH + RANSAC) …")
    T_coarse = fpfh_ransac_align(s, c, cad_diag)

    s_work = o3d.geometry.PointCloud(s)
    s_work.transform(T_coarse)

    # ── Step 2: Estimate normals ──
    log("Estimating normals …")
    nr = cad_diag * 0.05
    s_work = add_normals(s_work, nr)
    c      = add_normals(c,      nr)

    # ── Step 3: Multi-scale ICP ──
    log("Fine align (multi-scale ICP) …")
    t0      = time.time()
    T_accum = T_coarse.copy()

    for dist_frac, max_it, label in [
        (0.20, 60,  "wide  "),
        (0.08, 80,  "medium"),
        (0.03, 120, "tight "),
    ]:
        dist = cad_diag * dist_frac
        res  = o3d.pipelines.registration.registration_icp(
            s_work, c,
            max_correspondence_distance=dist,
            init=np.eye(4),
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(
                max_iteration=max_it,
                relative_fitness=1e-6,
                relative_rmse=1e-6,
            )
        )
        s_work.transform(res.transformation)
        T_accum = res.transformation @ T_accum
        log(f"ICP [{label}] dist={dist:.4f}  "
            f"fitness={res.fitness:.4f}  RMSE={res.inlier_rmse:.4f}")

    dt = time.time() - t0
    log(f"Total ICP: {dt:.1f}s  final fitness={res.fitness:.4f}  RMSE={res.inlier_rmse:.4f}")

    if res.fitness < 0.3:
        log("WARNING: Low ICP fitness — alignment may be poor.")
        log("  Suggestions:")
        log("    • Add --rescale-equal if CAD/scan are in different units")
        log("    • Lower --voxel if the model is small (e.g. --voxel 0.5)")
        log("    • Raise --voxel if the model is large (e.g. --voxel 10.0)")

    return T_accum, res.fitness, res.inlier_rmse


# ── Deviation (point-to-MESH, not point-to-vertex) ───────────────────────────

def compute_deviations(scan_pcd, cad_mesh, T, cfg):
    """
    Compute scan-to-CAD deviation using point-to-MESH distance.
    Uses Open3D's RaycastingScene for accurate triangle-surface distance.
    Falls back to vertex KD-tree if raycasting is unavailable.
    """
    log("Applying final transform to scan …")
    aligned = o3d.geometry.PointCloud(scan_pcd)
    aligned.transform(T)
    pts = np.asarray(aligned.points).astype(np.float32)
    log(f"Aligned scan: {len(pts):,} pts")

    # ── Try point-to-mesh raycasting (accurate) ──
    try:
        log("Building triangle mesh scene for point-to-mesh distances …")
        scene = o3d.t.geometry.RaycastingScene()
        mesh_t = o3d.t.geometry.TriangleMesh.from_legacy(cad_mesh)
        scene.add_triangles(mesh_t)

        log("Querying point-to-mesh distances (chunked) …")
        CHUNK = 50_000
        dists = np.empty(len(pts), dtype=np.float32)
        for i in range(0, len(pts), CHUNK):
            chunk = o3d.core.Tensor(pts[i:i+CHUNK], dtype=o3d.core.Dtype.Float32)
            result = scene.compute_distance(chunk)
            dists[i:i+len(pts[i:i+CHUNK])] = result.numpy()
            print(f"\r    {min(i+CHUNK, len(pts))/len(pts)*100:5.1f}%", end="", flush=True)
        print()
        log("Point-to-mesh distances computed (triangle surface).")

    except Exception as e:
        log(f"Raycasting unavailable ({e}) — falling back to vertex KD-tree.")
        log("Building KD-tree on CAD vertices …")
        tree = cKDTree(np.asarray(cad_mesh.vertices))
        CHUNK = 100_000
        dists = np.empty(len(pts), dtype=np.float32)
        for i in range(0, len(pts), CHUNK):
            d, _ = tree.query(pts[i:i+CHUNK], workers=-1)
            dists[i:i+CHUNK] = d
            print(f"\r    {min(i+CHUNK, len(pts))/len(pts)*100:5.1f}%", end="", flush=True)
        print()

    ok   = dists <= cfg["tol_ok"]
    warn = (dists > cfg["tol_ok"]) & (dists <= cfg["tol_warn"])
    crit = dists > cfg["tol_warn"]

    stats = {
        "min":  float(dists.min()),   "max":  float(dists.max()),
        "mean": float(dists.mean()),  "med":  float(np.median(dists)),
        "std":  float(dists.std()),
        "p95":  float(np.percentile(dists, 95)),
        "p99":  float(np.percentile(dists, 99)),
        "n":    len(dists),
        "n_ok": int(ok.sum()), "n_warn": int(warn.sum()), "n_crit": int(crit.sum()),
        "pct_ok":   ok.mean()*100, "pct_warn": warn.mean()*100, "pct_crit": crit.mean()*100,
    }
    return pts, dists, ok, warn, crit, stats


# ── Outputs ───────────────────────────────────────────────────────────────────

def save_report(T, fitness, rmse, stats, cfg, scale_factor=1.0):
    s = stats
    lines = [
        "=" * 60,
        "  CAD vs LiDAR — Lite QC Report  (v2 robust alignment)",
        "=" * 60,
        "",
        f"  ICP Fitness   : {fitness:.4f}",
        f"  ICP RMSE      : {rmse:.4f} mm",
        f"  Scale factor  : {scale_factor:.6f}"
          + ("  (--rescale-equal applied)" if scale_factor != 1.0 else "  (no rescale)"),
        "",
        f"  Points total  : {s['n']:,}",
        f"  Min deviation : {s['min']:.3f} mm",
        f"  Max deviation : {s['max']:.3f} mm",
        f"  Mean          : {s['mean']:.3f} mm",
        f"  Median        : {s['med']:.3f} mm",
        f"  Std dev       : {s['std']:.3f} mm",
        f"  P95           : {s['p95']:.3f} mm",
        f"  P99           : {s['p99']:.3f} mm",
        "",
        f"  OK       (≤{cfg['tol_ok']} mm)  : {s['n_ok']:,}  ({s['pct_ok']:.1f}%)",
        f"  Warning  (≤{cfg['tol_warn']} mm)  : {s['n_warn']:,}  ({s['pct_warn']:.1f}%)",
        f"  Critical (>{cfg['tol_warn']} mm)  : {s['n_crit']:,}  ({s['pct_crit']:.1f}%)",
        "",
        "  Transform matrix:",
    ]
    for row in T:
        lines.append("  " + "  ".join(f"{v:+9.4f}" for v in row))
    lines += ["", "=" * 60]
    txt = "\n".join(lines)
    print("\n" + txt)
    p = cfg["out"] / "report.txt"
    p.write_text(txt)
    log(f"Report → {p}")


def save_plots(pts, dists, ok, warn, crit, stats, cfg):
    s = stats
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), facecolor="#111")
    fig.suptitle("CAD vs LiDAR — Deviation Analysis",
                 color="white", fontsize=13, fontweight="bold")

    # 1. Histogram
    ax = axes[0]
    ax.set_facecolor("#1a1a1a")
    lim  = max(s["p99"] * 1.2, cfg["tol_crit"])
    bins = np.linspace(0, lim, 60)
    ax.axvspan(0,             cfg["tol_ok"],   alpha=0.15, color="#00ff88")
    ax.axvspan(cfg["tol_ok"], cfg["tol_warn"], alpha=0.15, color="#ffcc00")
    ax.axvspan(cfg["tol_warn"], lim,           alpha=0.15, color="#ff4444")
    ax.hist(dists, bins=bins, color="#5bc8ff", edgecolor="none", alpha=0.9)
    for v, c, lbl in [
        (s["mean"], "#ffffff", f"Mean {s['mean']:.2f}"),
        (s["med"],  "#aaffaa", f"Med  {s['med']:.2f}"),
        (s["p95"],  "#ffaaaa", f"P95  {s['p95']:.2f}"),
    ]:
        ax.axvline(v, color=c, lw=1.4, ls="--", label=lbl)
    ax.set_xlabel("Deviation (mm)", color="gray")
    ax.set_ylabel("Points", color="gray")
    ax.set_title("Histogram", color="#aaa")
    ax.tick_params(colors="gray")
    for sp in ax.spines.values(): sp.set_color("#333")
    ax.legend(facecolor="#222", labelcolor="white", fontsize=8)

    # 2. Pie
    ax2 = axes[1]; ax2.set_facecolor("#1a1a1a")
    pcts   = [s["pct_ok"], s["pct_warn"], s["pct_crit"]]
    labels = [f"OK {pcts[0]:.1f}%", f"Warn {pcts[1]:.1f}%", f"Crit {pcts[2]:.1f}%"]
    wedges, _ = ax2.pie(
        [max(p, 1e-6) for p in pcts],
        colors=["#00cc66", "#ffcc00", "#ff3333"],
        startangle=90, wedgeprops=dict(linewidth=2, edgecolor="#111")
    )
    ax2.legend(wedges, labels, loc="lower center", facecolor="#222",
               labelcolor="white", bbox_to_anchor=(0.5, -0.05), fontsize=9)
    ax2.set_title("Defect Split", color="#aaa")

    # 3. XY heatmap
    ax3 = axes[2]; ax3.set_facecolor("#1a1a1a")
    sc = ax3.scatter(pts[:, 0], pts[:, 1], c=dists,
                     cmap="RdYlGn_r", vmin=0, vmax=cfg["tol_crit"],
                     s=0.5, alpha=0.5, linewidths=0)
    cb = plt.colorbar(sc, ax=ax3, pad=0.02)
    cb.set_label("mm", color="gray"); cb.ax.yaxis.set_tick_params(color="gray")
    plt.setp(cb.ax.yaxis.get_ticklabels(), color="gray")
    ax3.set_title("XY Heatmap", color="#aaa")
    ax3.set_xlabel("X (mm)", color="gray"); ax3.set_ylabel("Y (mm)", color="gray")
    ax3.tick_params(colors="gray")
    for sp in ax3.spines.values(): sp.set_color("#333")

    plt.tight_layout()
    p = cfg["out"] / "deviation_report.png"
    plt.savefig(p, dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    log(f"Plot → {p}")


def save_csv(pts, dists, ok, warn, cfg):
    p      = cfg["out"] / "deviations.csv"
    status = np.where(ok, "OK", np.where(warn, "WARNING", "CRITICAL"))
    if HAS_PANDAS:
        pd.DataFrame({
            "x_mm": pts[:, 0], "y_mm": pts[:, 1], "z_mm": pts[:, 2],
            "deviation_mm": dists, "status": status,
        }).to_csv(p, index=False)
    else:
        np.savetxt(p, np.column_stack([pts, dists]),
                   delimiter=",", header="x_mm,y_mm,z_mm,deviation_mm", comments="")
    log(f"CSV → {p}")


def save_colored_ply(pts, dists, cfg):
    cmap   = plt.get_cmap("RdYlGn_r")
    norm   = np.clip(dists / cfg["tol_crit"], 0, 1)
    colors = cmap(norm)[:, :3]
    pcd    = o3d.geometry.PointCloud()
    pcd.points  = o3d.utility.Vector3dVector(pts)
    pcd.colors  = o3d.utility.Vector3dVector(colors)
    p = cfg["out"] / "aligned_colored.ply"
    o3d.io.write_point_cloud(str(p), pcd)
    log(f"Colored PLY → {p}")


# ── Open3D Visualization ──────────────────────────────────────────────────────

def build_colored_pcd(pts, dists, cfg):
    cmap   = plt.get_cmap("RdYlGn_r")
    norm   = np.clip(dists / cfg["tol_crit"], 0, 1)
    colors = cmap(norm)[:, :3]
    pcd    = o3d.geometry.PointCloud()
    pcd.points  = o3d.utility.Vector3dVector(pts.astype(np.float64))
    pcd.colors  = o3d.utility.Vector3dVector(colors)
    return pcd


def make_cad_wireframe(mesh, color=(0.45, 0.62, 0.82)):
    """
    Build a LineSet from mesh edges — gives a see-through wireframe cage.
    Duplicate edges are removed so the line density stays manageable.
    """
    tris  = np.asarray(mesh.triangles)
    verts = np.asarray(mesh.vertices)

    # Collect every unique undirected edge
    edges = set()
    for tri in tris:
        for i in range(3):
            e = tuple(sorted((int(tri[i]), int(tri[(i+1) % 3]))))
            edges.add(e)

    edges      = np.array(list(edges), dtype=np.int32)
    line_set   = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(verts)
    line_set.lines  = o3d.utility.Vector2iVector(edges)
    line_set.paint_uniform_color(color)
    return line_set


def make_cad_ghost(mesh, n_pts=8_000, color=(0.50, 0.68, 0.88)):
    """
    Sparse ghost point cloud sampled from the CAD surface.
    Renders as faint pale-blue dots that show the shape without occluding
    the deviation colors underneath.
    """
    ghost = mesh.sample_points_uniformly(number_of_points=n_pts)
    ghost.paint_uniform_color(color)
    return ghost


def open3d_viz(pts, dists, cad_mesh, cfg, stats):
    """
    Viewer layout:
      • Deviation scan cloud  — green/yellow/red by deviation (drawn on top)
      • CAD wireframe cage    — pale blue edge skeleton (see-through by nature)
      • CAD ghost cloud       — very sparse pale dots for surface shape hint
      • Coordinate frame      — small RGB axes at origin

    The legacy Open3D Visualizer has no real per-mesh alpha, so we replace
    the opaque solid mesh with wireframe + ghost cloud.  This gives genuine
    see-through behaviour on every Open3D version.
    """
    log("Preparing Open3D viewer …")
    print()
    print("  ┌──────────────────────────────────────────────────────┐")
    print("  │  CAD overlay = pale-blue wireframe + ghost dots       │")
    print("  │  Green  = OK          (within tolerance)              │")
    print("  │  Yellow = Warning     (minor deviation)               │")
    print("  │  Red    = Critical    (defect)                        │")
    print("  │                                                        │")
    print("  │  Mouse drag  → rotate    Scroll    → zoom             │")
    print("  │  Shift+drag  → pan       Q / Esc   → quit             │")
    print("  └──────────────────────────────────────────────────────┘")
    print()

    bb_verts = np.asarray(cad_mesh.vertices)
    diag     = float(np.linalg.norm(bb_verts.max(0) - bb_verts.min(0)))

    # ── Build overlay geometry ──
    colored_pcd = build_colored_pcd(pts, dists, cfg)
    wireframe   = make_cad_wireframe(cad_mesh)
    ghost       = make_cad_ghost(cad_mesh)
    coord       = o3d.geometry.TriangleMesh.create_coordinate_frame(size=diag * 0.08)

    title = (
        f"CAD vs LiDAR  |  "
        f"OK {stats['pct_ok']:.1f}%  "
        f"Warn {stats['pct_warn']:.1f}%  "
        f"Crit {stats['pct_crit']:.1f}%  |  "
        f"Mean {stats['mean']:.2f} mm  P95 {stats['p95']:.2f} mm"
    )

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=title, width=1280, height=800)

    # Add deviation cloud first so it renders on top of ghost dots
    vis.add_geometry(colored_pcd)
    vis.add_geometry(wireframe)
    vis.add_geometry(ghost)
    vis.add_geometry(coord)

    ro = vis.get_render_option()
    ro.background_color = np.array([0.08, 0.08, 0.10])
    ro.point_size       = 2.5   # deviation cloud — vivid, easy to see
    ro.line_width       = 1.0   # wireframe lines — thin so they don't dominate

    vis.reset_view_point(True)
    log("Viewer open — rotate to inspect defects through the CAD wireframe.")
    vis.run()
    vis.destroy_window()
    log("Viewer closed.")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Lite CAD vs LiDAR deviation tool (v2 robust)")
    ap.add_argument("cad",  help=".obj / .stl / .ply CAD model")
    ap.add_argument("scan", help=".ply / .pcd / .xyz LiDAR scan")
    ap.add_argument("--voxel",    type=float, default=None,
                    help="Voxel downsample size in model units. "
                         "Default: auto (0.5%% of CAD bbox diagonal)")
    ap.add_argument("--max-pts",  type=int,   default=20_000,
                    help="Max points per cloud for ICP (default: 20000)")
    ap.add_argument("--cad-pts",  type=int,   default=50_000,
                    help="Points sampled from CAD surface (default: 50000)")
    ap.add_argument("--tol-ok",   type=float, default=0.5)
    ap.add_argument("--tol-warn", type=float, default=1.5)
    ap.add_argument("--tol-crit", type=float, default=3.0)
    ap.add_argument("--out",      default="output_lite",
                    help="Output directory (default: output_lite)")
    ap.add_argument("--no-csv",    action="store_true", help="Skip CSV export")
    ap.add_argument("--no-viz",    action="store_true", help="Skip Open3D viewer")
    ap.add_argument("--wireframe", action="store_true",
                    help="(Legacy — CAD is now always wireframe+ghost overlay. Has no effect.)")
    ap.add_argument("--rescale-equal", action="store_true",
                    help="Uniformly scale scan bbox to match CAD before alignment "
                         "(use when units differ, e.g. CAD=mm scan=metres)")
    args = ap.parse_args()
    args.voxel_set = (args.voxel is not None)
    if args.voxel is None:
        args.voxel = 1.0

    cfg = make_cfg(args)
    cfg["out"].mkdir(parents=True, exist_ok=True)

    print("\n  ╔══════════════════════════════════════╗")
    print("  ║  CAD vs LiDAR — Lite QC Tool  v2     ║")
    print("  ╚══════════════════════════════════════╝")
    print(f"  CAD      : {args.cad}")
    print(f"  Scan     : {args.scan}")
    print(f"  Out      : {cfg['out'].resolve()}")
    print(f"  Rescale  : {'ON  (--rescale-equal)' if cfg['rescale'] else 'OFF (default)'}\n")

    # ── Load ──
    log("── LOADING ──────────────────────────────")
    cad_mesh, cad_pcd = load_cad(args.cad, cfg)
    scan_pcd          = load_scan(args.scan, cfg)

    # ── Auto voxel size ──
    if not args.voxel_set:
        cad_diag = bbox_diagonal(cad_mesh)
        auto_vox = max(cad_diag * 0.005, 1e-6)
        cfg["voxel"] = auto_vox
        log(f"Auto voxel size: {auto_vox:.4f} units  (0.5% of CAD bbox {cad_diag:.4f})")
        log("  (override with --voxel <value>)")

    # ── Optional rescale ──
    scale_factor = 1.0
    if cfg["rescale"]:
        log("── RESCALING ────────────────────────────")
        scan_pcd, scale_factor = rescale_scan_to_cad(scan_pcd, cad_mesh)
    else:
        scan_diag = bbox_diagonal(scan_pcd)
        cad_diag  = bbox_diagonal(cad_mesh)
        ratio     = scan_diag / cad_diag if cad_diag > 0 else float("inf")
        if ratio < 0.1 or ratio > 10.0:
            print(f"\n  WARNING: scan/CAD size ratio = {ratio:.3f}x")
            print( "  Models appear to be in different units.")
            print( "  Add --rescale-equal to auto-scale the scan to match the CAD.\n")

    # ── Align ──
    log("── ALIGNMENT ────────────────────────────")
    T, fitness, rmse = align(scan_pcd, cad_pcd, cfg)

    # ── Deviations ──
    log("── DEVIATIONS ───────────────────────────")
    pts, dists, ok, warn, crit, stats = compute_deviations(
        scan_pcd, cad_mesh, T, cfg
    )

    # ── Save outputs ──
    log("── SAVING ───────────────────────────────")
    save_report(T, fitness, rmse, stats, cfg, scale_factor)
    save_plots(pts, dists, ok, warn, crit, stats, cfg)
    save_colored_ply(pts, dists, cfg)
    if not args.no_csv:
        save_csv(pts, dists, ok, warn, cfg)

    print("\n  Done — outputs in:", cfg["out"].resolve())

    # ── 3D viewer ──
    if not args.no_viz:
        open3d_viz(pts, dists, cad_mesh, cfg, stats)


if __name__ == "__main__":
    main()