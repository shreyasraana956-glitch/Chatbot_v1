Catchment Parameters Automation Script (Q = CiA)
"""Catchment parameters for Q = CiA, fully automatic file search.
You give only the project folder. The code finds the layers itself, delineates the catchment,
and gives A, L, S, Tc (Kirpich), USDA soil class and weighted C (Subramanya Table 7.1).
Needs: pip install rasterio geopandas numpy
"""
import re
import sys
from pathlib import Path
try:
    import numpy as np
    import rasterio
    import geopandas as gpd
    from rasterio.transform import xy, rowcol
    from rasterio.warp import transform as wtransform
except ImportError as e:
    raise SystemExit(f"Missing package ({e.name}). Install once with:\n"
                     f"    {sys.executable} -m pip install numpy rasterio geopandas")

# ======================= TABLES =======================
SOIL_COLS = ["Sandy Loam", "Clay and Silty Loam", "Stiff Clay"]
T71B = {   # Table 7.1(b): land cover -> slope band -> value for each soil column
    "Cultivated Land": {"0-5": (0.30, 0.50, 0.60), "5-10": (0.40, 0.60, 0.70), "10-30": (0.52, 0.72, 0.82)},
    "Pasture Land":    {"0-5": (0.10, 0.30, 0.40), "5-10": (0.16, 0.36, 0.55), "10-30": (0.22, 0.42, 0.60)},
    "Forest Land":     {"0-5": (0.10, 0.30, 0.40), "5-10": (0.25, 0.35, 0.50), "10-30": (0.30, 0.50, 0.60)},
}
T71A = {   # Table 7.1(a): ranges, the highest value is always taken
    "Residential, multi-units attached": (0.60, 0.75),
}
DIRECT = {"sandy loam": "Sandy Loam", "clay loam": "Clay and Silty Loam",
          "silt loam": "Clay and Silty Loam", "silty clay loam": "Clay and Silty Loam",
          "clay": "Stiff Clay"}
ESA = {0: "No data", 10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland", 50: "Built-up",
       60: "Bare", 70: "Snow/ice", 80: "Water", 90: "Wetland", 95: "Mangroves", 100: "Moss"}
USER_C = {20: (0.30, "not in Table 7.1, your value from IRC SP:42"),
          60: (0.60, "not in Table 7.1, your value from IRC SP:42"),
          80: (1.00, "open water, runoff coefficient taken as 1"),
          90: (0.10, "not in Table 7.1, your value for wetland")}
OFF = {1: (-1, 1), 2: (-1, 0), 3: (-1, -1), 4: (0, -1), 5: (1, -1), 6: (1, 0), 7: (1, 1), 8: (0, 1)}

# ======================= HELPERS =======================
def norm(p):
    return re.sub(r"[^a-z0-9]", "", Path(p).stem.lower())

def is_utm(c):
    e = c.to_epsg() if c else None
    return e is not None and (32601 <= e <= 32660 or 32701 <= e <= 32760)

def show(p):
    try:
        return str(Path(p).relative_to(folder))
    except ValueError:
        return str(p)

def menu(label, pool, optional=False):
    print(f"\n{label}: pick one")
    for i, p in enumerate(pool, 1):
        print(f"  {i}. {show(p)}")
    if optional:
        print("  0. skip")
    while True:
        v = input("Enter number: ").strip()
        if v.isdigit() and (1 <= int(v) <= len(pool) or (optional and v == "0")):
            return None if v == "0" else pool[int(v) - 1]

def choose(label, scored, fallback_pool, optional=False):
    """scored = [(score, path)]; the top score wins, a tie or no match asks you"""
    if scored:
        best = max(s for s, _ in scored)
        top = [p for s, p in scored if s == best]
        if len(top) == 1:
            print(f"  {label:<22} {show(top[0])}")
            return top[0]
        return menu(f"{label} (several equal matches)", top, optional)
    print(f"  {label:<22} not found by name")
    return menu(f"{label} (choose from all files)", fallback_pool, optional) if fallback_pool else None

def raster_ok(p):
    try:
        with rasterio.open(p) as r:
            return r.crs is not None
    except Exception:
        return False

def read_vec(p):
    try:
        g = gpd.read_file(p)
        return g if len(g) and g.crs is not None else None
    except Exception:
        return None

# ======================= FIND LAYERS =======================
folder = Path(input("Paste your QGIS project folder path: ").strip().strip('"'))
if not folder.is_dir():
    raise SystemExit("Folder not found.")
rasters = sorted(p for p in folder.rglob("*") if p.suffix.lower() in (".tif", ".tiff") and raster_ok(p))
vectors = sorted(p for p in folder.rglob("*") if p.suffix.lower() in (".gpkg", ".shp"))
print("""
==================== INPUTS THIS PROGRAM NEEDS ====================
These files must be inside the project folder (subfolders are fine):

REQUIRED
  1. Flow direction raster   .tif, "flow dir" in the name, r.watershed codes 1-8, UTM
  2. Filled DEM raster       .tif, "dem" in the name (best "filled"), same grid as the flow direction
  3. Outlet point            .gpkg or .shp point layer (one outlet point, or many points and you type x,y)

FOR THE RUNOFF COEFFICIENT C
  4. Land cover raster       ESA WorldCover .tif covering the whole catchment
  5. Sand raster             .tif, "sand" in the name (SoilGrids), covering the catchment
  6. Silt raster             .tif, "silt" in the name
  7. Clay raster             .tif, "clay" in the name

OPTIONAL
  8. QGIS L path             one line layer (.gpkg or .shp, e.g. far_path_L or longest flow path)
                             that ends at the outlet; without it only the Python L is used

YOU WILL ALSO BE ASKED FOR
  - the rainfall intensity i (mm/hr) for each L method (from your IDF / friend's part)
  - the outlet x,y only if the outlet file has many points
  - which L to use (QGIS or Python) if the two do not match
===================================================================
""")
print(f"Found {len(rasters)} rasters and {len(vectors)} vector files. Auto-detected layers:")

# --- flow direction: name has 'flow dir' and values only 0-8 (r.watershed codes) ---
def valid_fd(p):
    with rasterio.open(p) as r:
        a = r.read(1)
        if r.nodata is not None:
            a = a[a != r.nodata]
    u = set(np.unique(np.abs(a)).tolist())
    return a.size > 0 and u <= set(range(9)) and len(u) > 2

fd_cand = []
for p in rasters:
    if "flowdir" in norm(p):
        try:
            if valid_fd(p):
                with rasterio.open(p) as r:
                    fd_cand.append((2 * is_utm(r.crs), p))
        except Exception:
            pass
f_fd = choose("Flow direction", fd_cand, rasters)
if f_fd is None:
    raise SystemExit("Flow direction raster is required.")
with rasterio.open(f_fd) as r:
    fd_shape, fd_T, fd_crs = r.shape, r.transform, r.crs

# --- filled DEM on the same grid as the flow direction ---
dem_cand = []
for p in rasters:
    n = norm(p)
    if "dem" in n:
        with rasterio.open(p) as r:
            if r.shape == fd_shape and np.allclose(tuple(r.transform)[:6], tuple(fd_T)[:6], atol=1e-3):
                dem_cand.append((2 * ("fill" in n) + 1, p))
f_dem = choose("Filled DEM", dem_cand, rasters)

# --- outlet point ---
out_cand = []
for p in vectors:
    n = norm(p)
    if "outlet" in n:
        g = read_vec(p)
        if g is not None and set(g.geom_type) <= {"Point"}:
            out_cand.append((2 * ("final" in n) + 1 + 4 * (len(g) == 1), p))
pt_files = [p for p in vectors if (read_vec(p) is not None and set(read_vec(p).geom_type) <= {"Point"})]
f_out = choose("Outlet point", out_cand, pt_files)
if f_out is None:
    raise SystemExit("Outlet point is required.")

f_pathL = None

# ======================= READ DEM, OUTLET =======================
with rasterio.open(f_dem) as r:
    dem = r.read(1).astype(float)
    T, res, crs = r.transform, r.res[0], r.crs
    if r.nodata is not None:
        dem[dem == r.nodata] = np.nan
with rasterio.open(f_fd) as r:
    raw = r.read(1)
    fd = np.abs(raw)
    if r.nodata is not None:
        fd[raw == r.nodata] = 0
h, w = fd.shape
if not is_utm(crs):
    print(f"\nWARNING: the DEM CRS is {crs}, not UTM. Lengths and areas will be distorted. Reproject the DEM and flow direction to UTM first.")
    if input("Continue anyway? (y/n): ").strip().lower() != "y":
        raise SystemExit("Stopped.")

g_out = read_vec(f_out).to_crs(crs)
if len(g_out) > 1:
    print(f"\nThe outlet file has {len(g_out)} points (first 10 shown):")
    for i, geom in enumerate(g_out.geometry[:10], 1):
        print(f"  {i}. x = {geom.x:.1f}, y = {geom.y:.1f}")
    print("Type the number of the outlet, OR type its coordinates as x,y (e.g. from your QGIS result table)")
    print("and the nearest point will be used.")
    while True:
        v = input("Outlet: ").strip()
        if v.isdigit() and 1 <= int(v) <= len(g_out):
            idx = int(v) - 1
            break
        if "," in v:
            try:
                px_, py_ = (float(t) for t in v.split(","))
            except ValueError:
                continue
            dd = np.hypot(g_out.geometry.x - px_, g_out.geometry.y - py_)
            idx = int(dd.values.argmin())
            print(f"Nearest point: number {idx+1}, {dd.iloc[idx]:.2f} m away")
            break
    out_pt = g_out.geometry.iloc[idx]
    print(f"Outlet used: x = {out_pt.x:.2f}, y = {out_pt.y:.2f}")
else:
    out_pt = g_out.geometry.iloc[0]
oa, ob = rowcol(T, out_pt.x, out_pt.y)
out = (int(oa), int(ob))
if not (0 <= out[0] < h and 0 <= out[1] < w):
    raise SystemExit("Outlet is outside the DEM. Check the outlet file.")

# --- QGIS L path (optional): any single line that ends at the outlet ---
pl_cand = []
for p in vectors:
    g = read_vec(p)
    if g is None or len(g) != 1 or "Line" not in g.geom_type.iloc[0]:
        continue
    try:
        ln = g.to_crs(crs).geometry.iloc[0]
        pp = np.array([q for part in getattr(ln, "geoms", [ln]) for q in part.coords])[:, :2]
    except Exception:
        continue
    de = min(np.hypot(*(pp[0] - [out_pt.x, out_pt.y])), np.hypot(*(pp[-1] - [out_pt.x, out_pt.y])))
    if de <= 3 * res:
        n = norm(p)
        pl_cand.append((2 * (("farpathl" in n and "len" not in n) or "longestflowpath" in n), p))
f_pathL = choose("QGIS L path", pl_cand, [], optional=True) if pl_cand else None
if f_pathL is None:
    print(f"  {'QGIS L path':<22} none found (Python L only)")

# ======================= CATCHMENT, A =======================
rr, cc = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
tr, tc = np.full((h, w), -1), np.full((h, w), -1)
for code, (dr, dc) in OFF.items():
    m_ = fd == code
    tr[m_], tc[m_] = rr[m_] + dr, cc[m_] + dc
valid = (tr >= 0) & (tr < h) & (tc >= 0) & (tc < w)
mask = np.zeros((h, w), bool)
mask[out] = True
while True:
    new = np.zeros((h, w), bool)
    new[valid] = mask[tr[valid], tc[valid]]
    new &= ~mask
    if not new.any():
        break
    mask |= new
A_m2 = mask.sum() * res**2
print(f"\nCatchment cells = {mask.sum()}   A = {A_m2/1e6:.4f} km2 = {A_m2/1e4:.2f} ha")

rows, cols = np.where(mask)
cx, cy = xy(T, rows, cols)
cx, cy = np.array(cx), np.array(cy)

def sample_catchment(path):
    """raster value under each catchment cell centre (nan where outside / nodata)"""
    with rasterio.open(path) as r:
        x, y = (cx, cy) if r.crs == crs else wtransform(crs, r.crs, cx.tolist(), cy.tolist())
        a, b = rowcol(r.transform, np.array(x), np.array(y))
        a, b = np.array(a), np.array(b)
        ok = (a >= 0) & (a < r.height) & (b >= 0) & (b < r.width)
        band = r.read(1).astype(float)
        if r.nodata is not None:
            band[band == r.nodata] = np.nan
        v = np.full(a.shape, np.nan)
        v[ok] = band[a[ok], b[ok]]
    return v

def inside(src):
    """True for raster cells whose centre lies in the catchment (any CRS)"""
    r2, c2 = np.meshgrid(np.arange(src.height), np.arange(src.width), indexing="ij")
    x2, y2 = xy(src.transform, r2.ravel(), c2.ravel())
    if src.crs != crs:
        x2, y2 = wtransform(src.crs, crs, list(x2), list(y2))
    a, b = rowcol(T, np.array(x2), np.array(y2))
    a, b = np.array(a), np.array(b)
    ok = (a >= 0) & (a < h) & (b >= 0) & (b < w)
    res_ = np.zeros(a.shape, bool)
    res_[ok] = mask[a[ok], b[ok]]
    return res_.reshape(src.height, src.width)

# --- land cover and soil: the file must cover the catchment ---
def cover_score(p, extra=0, esa=False):
    try:
        v = sample_catchment(p)
    except Exception:
        return None
    cov = np.mean(~np.isnan(v))
    if esa and not set(np.unique(v[~np.isnan(v)]).astype(int).tolist()) <= set(ESA):
        return None
    with rasterio.open(p) as r:
        u = is_utm(r.crs)
    return (4 if cov >= 0.99 else cov) + 2 * u + extra

lc_cand = []
for p in rasters:
    n = norm(p)
    if any(k in n for k in ("landcover", "lulc", "worldcover", "esa")):
        s = cover_score(p, ("reproject" in n) + ("final" in n), esa=True)
        if s is not None:
            lc_cand.append((s, p))
f_lc = choose("Land cover", lc_cand, rasters, optional=True)

f_soil = {}
for name in ("sand", "silt", "clay"):
    cand = []
    for p in rasters:
        n = norm(p)
        if name in n and "rough" not in n:
            s = cover_score(p, ("utm" in n))
            if s is not None:
                cand.append((s, p))
    f_soil[name] = choose(f"{name.capitalize()} raster", cand, rasters, optional=True)

# ======================= FAR POINT, dH =======================
dist = np.hypot(cx - out_pt.x, cy - out_pt.y)
k = dist.argmax()
far = (int(rows[k]), int(cols[k]))
dH = dem[far] - dem[out]
print(f"Far point cell = {far}, straight-line {dist[k]:.2f} m, dH = {dH:.1f} m")

# ======================= L: QGIS path and Python trace =======================
def trace_L():
    u, L_, n = far, 0.0, 0
    while u != out and n < h * w:
        d = int(fd[u])
        if d not in OFF:
            return None
        dr, dc = OFF[d]
        v = (u[0] + dr, u[1] + dc)
        if not (0 <= v[0] < h and 0 <= v[1] < w) or not mask[v]:
            return None
        L_ += res * (2**0.5 if dr and dc else 1)
        u, n = v, n + 1
    return L_ if u == out else None

def band_of(p):
    return "0-5" if p <= 5 else ("5-10" if p <= 10 else "10-30")

def kirpich(L_, S_):                        # L in m, S in m/m, Tc in min
    return 0.01947 * L_**0.77 * S_**-0.385

cands = {}
if f_pathL is not None:
    try:
        line = read_vec(f_pathL).to_crs(crs).geometry.iloc[0]
        pts = np.array([q for part in getattr(line, "geoms", [line]) for q in part.coords])[:, :2]
        d0 = np.hypot(*(pts[0] - [out_pt.x, out_pt.y]))
        d1 = np.hypot(*(pts[-1] - [out_pt.x, out_pt.y]))
        fx, fy = pts[0] if d0 > d1 else pts[-1]          # far end of the QGIS path
        fa, fb = rowcol(T, fx, fy)
        dH_q = dem[int(fa), int(fb)] - dem[out]
        cands["QGIS L path"] = (line.length, dH_q)
    except Exception as e:
        print("QGIS L path could not be read:", e)
py_L = trace_L()
if py_L:
    cands["Python flow-direction trace"] = (py_L, dH)
if not cands:
    raise SystemExit("No L could be found (no usable QGIS path and the flow-direction trace failed).")

info = {k_: dict(L=v[0], dH=v[1], S=v[1] / v[0], Tc=kirpich(v[0], v[1] / v[0]), band=band_of(100 * v[1] / v[0]))
        for k_, v in cands.items()}
print("\nLength options:")
print(f"{'Method':<30}{'L (m)':>10}{'dH (m)':>9}{'S (m/m)':>11}{'S (%)':>8}{'Tc (min)':>10}{'Slope band':>12}")
for k_, v in info.items():
    print(f"{k_:<30}{v['L']:>10.2f}{v['dH']:>9.1f}{v['S']:>11.6f}{100*v['S']:>8.3f}{v['Tc']:>10.2f}{v['band']:>12}")

TOL = 1.0   # metres: L values closer than this are treated as the same
if len(info) == 2 and abs(py_L - cands["QGIS L path"][0]) > TOL:
    q, p = info["QGIS L path"], info["Python flow-direction trace"]
    dL, dT = p["L"] - q["L"], p["Tc"] - q["Tc"]
    print(f"\nL does NOT match: Python - QGIS = {dL:+.2f} m ({100*dL/q['L']:+.2f} %)")
    if abs(p["dH"] - q["dH"]) > 0.05:
        print(f"dH changes from {q['dH']:.1f} to {p['dH']:.1f} m (the two methods use different far points)")
    print(f"S  changes from {q['S']:.6f} to {p['S']:.6f} ({100*(p['S']-q['S'])/q['S']:+.2f} %)")
    print(f"Tc changes from {q['Tc']:.2f} to {p['Tc']:.2f} min ({dT:+.2f} min, {100*dT/q['Tc']:+.2f} %)")
    if q["band"] == p["band"]:
        print(f"Both give slope band {q['band']} %, so C does not change; only S and Tc (and so i and Q) change.")
        print("Suggestion: use QGIS L path if you must match your QGIS results; use the Python trace if the code must run without QGIS.")
    else:
        print(f"The slope band changes ({q['band']} % vs {p['band']} %), so C will change too. Check this with your guide before choosing.")
    while True:
        ch = input("\nWhich L should be used? Enter 1 for QGIS L path, 2 for Python trace: ").strip()
        if ch in ("1", "2"):
            break
    L_src = "QGIS L path" if ch == "1" else "Python flow-direction trace"
elif len(info) == 2:
    L_src = "QGIS L path"
    print("\nQGIS and Python L match, QGIS L path is used.")
else:
    L_src = list(info)[0]
    print(f"\nOnly one L is available, {L_src} is used.")
L, S, Tc, dH = info[L_src]["L"], info[L_src]["S"], info[L_src]["Tc"], info[L_src]["dH"]
S_pct = S * 100
print(f"\nL used = {L:.2f} m ({L_src})   S = {S:.6f} ({S_pct:.3f} %)")
print(f"Tc (Kirpich) = {Tc:.2f} min = {Tc/60:.3f} h")

# ======================= SOIL: USDA triangle =======================
def usda(sa, si, cl):
    if si + 1.5 * cl < 15: return "sand"
    if si + 1.5 * cl >= 15 and si + 2 * cl < 30: return "loamy sand"
    if (7 <= cl < 20 and sa > 52 and si + 2 * cl >= 30) or (cl < 7 and si < 50 and si + 2 * cl >= 30): return "sandy loam"
    if 7 <= cl < 27 and 28 <= si < 50 and sa <= 52: return "loam"
    if (si >= 50 and 12 <= cl < 27) or (50 <= si < 80 and cl < 12): return "silt loam"
    if si >= 80 and cl < 12: return "silt"
    if 20 <= cl < 35 and si < 28 and sa > 45: return "sandy clay loam"
    if 27 <= cl < 40 and 20 < sa <= 45: return "clay loam"
    if 27 <= cl < 40 and sa <= 20: return "silty clay loam"
    if cl >= 35 and sa > 45: return "sandy clay"
    if cl >= 40 and si >= 40: return "silty clay"
    if cl >= 40 and sa <= 45 and si < 40: return "clay"
    return "unclassified"

def xy_tri(si, cl):
    return si + 0.5 * cl, (3 ** 0.5 / 2) * cl

def nearest_column(sa, si, cl):
    own = usda(sa, si, cl)
    if own in DIRECT:
        return own, DIRECT[own], own, 0.0
    px, py = xy_tri(si, cl)
    best = (1e9, None, None)
    for c in range(0, 101):
        for si_ in range(0, 101 - c):
            k_ = usda(100 - c - si_, si_, c)
            if k_ in DIRECT:
                x, y = xy_tri(si_, c)
                d = ((x - px) ** 2 + (y - py) ** 2) ** 0.5
                if d < best[0]:
                    best = (d, k_, DIRECT[k_])
    return own, best[2], best[1], best[0]

def mean_in(path):
    with rasterio.open(path) as r:
        v = r.read(1).astype(float)
        if r.nodata is not None:
            v[v == r.nodata] = np.nan
        vals = v[inside(r)]
    vals = vals[~np.isnan(vals)]
    return vals.mean() if vals.size else np.nanmean(sample_catchment(path))

final_extra = ""
Q, i_val, q_sentence = None, None, None
if f_lc is None or any(f_soil[n] is None for n in f_soil):
    print("\nLand cover or soil layer missing, C was not calculated.")
    Ce, soil, col_name, band = None, "n/a", "n/a", band_of(S_pct)
    soil_why, notes = "Soil / land cover layer not available.", []
else:
    sand, silt, clay = (mean_in(f_soil[n]) for n in ("sand", "silt", "clay"))
    tot_s = sand + silt + clay
    sa, si, cl = 100 * sand / tot_s, 100 * silt / tot_s, 100 * clay / tot_s
    soil = usda(sa, si, cl)
    print(f"\nSoil means (g/kg): sand {sand:.2f}  silt {silt:.2f}  clay {clay:.2f}")
    print(f"Soil %: sand {sa:.2f}  silt {si:.2f}  clay {cl:.2f}")
    print(f"USDA soil class (triangle): {soil}")
    if soil == "unclassified":
        raise SystemExit("Soil point fell on a triangle boundary gap, check the percentages.")
    own, col_name, near_cls, dist_t = nearest_column(sa, si, cl)
    col = SOIL_COLS.index(col_name)
    if dist_t == 0:
        soil_why = (f"Soil: sand {sa:.2f} %, silt {si:.2f} %, clay {cl:.2f} % meet at '{soil}' on the USDA triangle, "
                    f"which has its own column ({col_name}) in Table 7.1(b).")
        print(f"Table 7.1(b) soil column: {col_name}  (the class '{soil}' has its own column)")
    else:
        soil_why = (f"Soil: sand {sa:.2f} %, silt {si:.2f} %, clay {cl:.2f} % meet at '{soil}', which has no column in Table 7.1(b); "
                    f"the nearest soil on the triangle is {near_cls} ({dist_t:.1f} points away), so column {col_name} is used.")
        print(f"'{soil}' has no column in Table 7.1(b). Nearest soil on the triangle: {near_cls} "
              f"({dist_t:.1f} points away) -> column {col_name}")
    band = band_of(S_pct)
    if S_pct > 30:
        print(f"WARNING: S = {S_pct:.2f} % is above the table range (30 %), the 10-30 band is used.")
    print(f"Slope band: {band} %  (S = {S_pct:.3f} %)")

    # ======================= LAND COVER, C =======================
    def pick_C(code, bnd=None):
        bnd = bnd or band
        if code in (10, 30, 40):
            name = {10: "Forest Land", 30: "Pasture Land", 40: "Cultivated Land"}[code]
            c = T71B[name][bnd][col]
            return c, f"{name} row, slope {bnd} %, soil column {col_name} gives a single value {c:.2f}."
        if code == 50:
            lo, hi = T71A["Residential, multi-units attached"]
            return hi, (f"Built-up taken as residential multi-units attached (Table 7.1(a), range {lo:.2f}-{hi:.2f}); "
                        f"highest value {hi:.2f} used as per your rule, and a higher C gives a safer (larger) design discharge.")
        if code in USER_C:
            c, src = USER_C[code]
            return c, f"{src}; C = {c:.2f}."
        return None

    with rasterio.open(f_lc) as r:
        lc = r.read(1)
        m = inside(r)
    codes, counts = np.unique(lc[m], return_counts=True)
    tot = counts.sum()
    A_ha = A_m2 / 1e4
    print(f"\n{'Code':<7}{'Class':<12}{'Pixels':>9}{'Area ha':>10}{'%':>8}{'C':>6}")
    num = den = 0.0
    notes = []
    cnt, cval = {}, {}
    for code, n in zip(codes, counts):
        code = int(code)
        p = pick_C(code)
        print(f"lc_{code:<4}{ESA.get(code, '?'):<12}{n:>9}{A_ha*n/tot:>10.2f}{100*n/tot:>8.3f}{(f'{p[0]:.2f}' if p else '-'):>6}")
        if p:
            num += p[0] * n
            den += n
            cnt[code], cval[code] = n, p[0]
            notes.append(f"lc_{code} {ESA.get(code)}: {p[1]}")
        elif code != 0:
            print(f"   WARNING: no C rule for lc_{code}, left out of Ce")
    Ce = num / den
    print(f"Weighted C (Ce) = {Ce:.4f}")

    # ---------- Q = CiA for each L method ----------
    def ce_for(bnd):
        nn = dd = 0.0
        for code_, n_ in zip(codes, counts):
            pc = pick_C(int(code_), bnd)
            if pc:
                nn += pc[0] * n_
                dd += n_
        return nn / dd

    A_km2 = A_m2 / 1e6
    res_q = {}
    order = [L_src] + [k_ for k_ in info if k_ != L_src]
    print()
    last_i = None
    for m_ in order:
        v = info[m_]
        while True:
            hint = f" (Enter = same as before, {last_i:g})" if last_i is not None else ""
            i_txt = input(f"Rainfall intensity i in mm/hr for {m_} (Tc = {v['Tc']:.2f} min){hint}, or type skip: ").strip().lower()
            if i_txt == "skip":
                res_q = {}
                break
            if not i_txt and last_i is not None:
                i_ = last_i
                break
            try:
                i_ = float(i_txt.replace(",", "."))
                if i_ > 0:
                    break
            except ValueError:
                pass
            print("Please type a number (mm/hr), for example 49.2")
        if i_txt == "skip":
            break
        last_i = i_
        C_ = Ce if m_ == L_src else ce_for(v["band"])
        res_q[m_] = dict(i=i_, C=C_, Q=0.278 * C_ * i_ * A_km2, **v)
    if res_q:
        print(f"\nQ = 0.278 x C x i x A  (A = {A_km2:.4f} km2)")
        print(f"{'Method':<30}{'L (m)':>10}{'S (%)':>8}{'Tc (min)':>10}{'C':>8}{'i':>7}{'Q (m3/s)':>11}")
        for m_, r_ in res_q.items():
            print(f"{m_:<30}{r_['L']:>10.2f}{100*r_['S']:>8.3f}{r_['Tc']:>10.2f}{r_['C']:>8.4f}{r_['i']:>7g}{r_['Q']:>11.2f}")
        Q, i_val = res_q[L_src]["Q"], res_q[L_src]["i"]
        if len(res_q) == 2:
            qq, pp = res_q["QGIS L path"], res_q["Python flow-direction trace"]
            dq = pp["Q"] - qq["Q"]
            pct = 100 * dq / qq["Q"]
            level = ("negligible, so either can be used" if abs(pct) < 1 else
                     "small and acceptable" if abs(pct) < 5 else
                     "significant, check this with your guide")
            if abs(pp["C"] - qq["C"]) < 1e-9 and abs(pp["i"] - qq["i"]) < 1e-9:
                why = (f"Q stays the same because C, i and A are unchanged; L and S only change Tc "
                       f"({qq['Tc']:.2f} vs {pp['Tc']:.2f} min), so Q changes only if i is recalculated for each Tc "
                       f"(a shorter Tc gives a higher i and a higher Q).")
            else:
                why = (f"the difference comes from "
                       f"{'C' if abs(pp['C'] - qq['C']) >= 1e-9 else ''}"
                       f"{' and ' if abs(pp['C'] - qq['C']) >= 1e-9 and abs(pp['i'] - qq['i']) >= 1e-9 else ''}"
                       f"{'i' if abs(pp['i'] - qq['i']) >= 1e-9 else ''} changing with Tc and slope.")
            q_sentence = (f"With the QGIS L = {qq['L']:.0f} m, S = {100*qq['S']:.3f} %, Tc = {qq['Tc']:.1f} min, Q = {qq['Q']:.2f} m3/s; "
                          f"with the Python L = {pp['L']:.0f} m, S = {100*pp['S']:.3f} %, Tc = {pp['Tc']:.1f} min, Q = {pp['Q']:.2f} m3/s, "
                          f"a change of {dq:+.2f} m3/s ({pct:+.3f} %), which is {level}; {why}")

# ======================= REFERENCES, FINAL RESULTS, SOURCES =======================
print("\n" + "-" * 46)
print("REFERENCES (why each choice was made)")
print(f" - {soil_why}")
print(f" - Slope: S = dH/L = {dH:.1f}/{L:.2f} = {S_pct:.3f} %, which falls in the {band} % band of Table 7.1(b).")
print(f" - L: taken from {L_src}; the far point is the catchment cell farthest from the outlet.")
print(" - Tc: Kirpich, Tc = 0.01947 L^0.77 S^-0.385 (L in m, S in m/m, Tc in min).")
for t in notes:
    print(" -", t)
print("-" * 46)

print("\n" + "=" * 46)
print("FINAL RESULTS (for Q = CiA)")
print(f"A    = {A_m2/1e6:.4f} km2 = {A_m2/1e4:.2f} ha")
print(f"L    = {L:.2f} m  ({L_src})")
print(f"S    = {S:.6f} m/m   dH = {dH:.1f} m")
print(f"Tc   = {Tc:.2f} min (Kirpich)")
print(f"Soil = {soil} -> {col_name};  slope band {band} %")
print("C    = " + (f"{Ce:.4f}" if Ce is not None else "not calculated"))
if Q is not None:
    print(f"i    = {i_val:g} mm/hr")
    print(f"Q    = {Q:.2f} m3/s   (Q = 0.278 C i A, A in km2)")
print("=" * 46)
if q_sentence:
    print(q_sentence)

print("\nSOURCES (where each value was taken from)")
print(" - Runoff coefficient C: Subramanya, Engineering Hydrology, Table 7.1(a) and Table 7.1(b); weighted C = sum(C x area) / sum(area), Eq. 7.5.")
print(" - Soil class: USDA soil texture triangle on catchment mean sand, silt, clay (SoilGrids 250 m, 0-5 cm).")
print(" - Land cover: ESA WorldCover classes; shrubland and bare C from IRC SP:42-2014 (your values); water C = 1.")
print(" - Tc: Kirpich formula, Tc = 0.01947 L^0.77 S^-0.385.")
print(f" - L: {L_src} (QGIS = GRASS r.drain path on the filled DEM; Python = flow-direction trace over r.watershed codes).")
print(" - A: number of cells draining to the outlet x cell area; S = dH / L with dH from the filled DEM.")

