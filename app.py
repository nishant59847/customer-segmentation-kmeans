from flask import Flask, request, render_template_string
import pandas as pd
import numpy as np
import random
import math
import copy

app = Flask(__name__)

# ══════════════════════════════════════════════════════════════
#  PART 1 — PRODUCTION-SAFE ENCODING
#  Fixed mapping — stable across dataset changes.
#  Unknown professions get fallback value of 0.
# ══════════════════════════════════════════════════════════════

PROFESSION_MAP = {
    "Healthcare":       1,
    "Engineer":         2,
    "Lawyer":           3,
    "Entertainment":    4,
    "Artist":           5,
    "Executive":        6,
    "Doctor":           7,
    "Homemaker":        8,
    "Marketing":        9,
    "Technician":      10,
    "Teacher":         11,
    "Accountant":      12,
    "Pilot":           13,
    "Salesperson":     14,
    "Chef":            15,
    "Manager":         16,
}

GENDER_MAP = {"Male": 1, "Female": 0}

def encode_profession(val):
    """Safely encode a profession string. Returns 0 for unknown values."""
    return PROFESSION_MAP.get(str(val).strip().title(), 0)

def encode_gender(val):
    """Safely encode gender. Returns 0.5 for unknown values."""
    return GENDER_MAP.get(str(val).strip().title(), 0)


# ══════════════════════════════════════════════════════════════
#  KMEANS FROM SCRATCH (unchanged custom implementation)
# ══════════════════════════════════════════════════════════════

def min_max_scaling(df):
    """Scale each column to [0, 1]. Returns scaled df + min/max dicts."""
    scaled_df = df.copy()
    mins, maxs = {}, {}
    for col in df.columns:
        mins[col] = df[col].min()
        maxs[col] = df[col].max()
        rng = maxs[col] - mins[col]
        scaled_df[col] = (df[col] - mins[col]) / rng if rng != 0 else 0.0
    return scaled_df, mins, maxs

def scale_new_point(point, mins, maxs):
    """Scale a single new data point using pre-computed min/max."""
    scaled = []
    for i, key in enumerate(mins.keys()):
        rng = maxs[key] - mins[key]
        scaled.append((point[i] - mins[key]) / rng if rng != 0 else 0.0)
    return scaled

def euclidean_distance(p1, p2):
    return math.sqrt(sum((p1[i] - p2[i]) ** 2 for i in range(len(p1))))

def initialize_centroids(data, k):
    return random.sample(data, k)

def assign_clusters(data, centroids):
    clusters = [[] for _ in range(len(centroids))]
    labels = []
    for point in data:
        distances = [euclidean_distance(point, c) for c in centroids]
        idx = distances.index(min(distances))
        clusters[idx].append(point)
        labels.append(idx)
    return clusters, labels

def update_centroids(clusters):
    new_centroids = []
    for cluster in clusters:
        if not cluster:
            new_centroids.append([0.0] * len(clusters[0][0]))
            continue
        mean = [sum(p[i] for p in cluster) / len(cluster) for i in range(len(cluster[0]))]
        new_centroids.append(mean)
    return new_centroids

def kmeans(data, k, max_iterations=100):
    """Run K-Means clustering from scratch. Returns centroids, clusters, labels."""
    centroids = initialize_centroids(data, k)
    for _ in range(max_iterations):
        clusters, labels = assign_clusters(data, centroids)
        new_centroids = update_centroids(clusters)
        if new_centroids == centroids:
            break
        centroids = copy.deepcopy(new_centroids)
    return centroids, clusters, labels


# ══════════════════════════════════════════════════════════════
#  PART 3 — MANUAL PCA USING NUMPY ONLY (no sklearn)
#  Steps: center data → covariance matrix → eigen decomposition
#         → project onto top-2 eigenvectors
# ══════════════════════════════════════════════════════════════

def manual_pca(data_array, n_components=2):
    """
    PCA from scratch using NumPy.
    Returns:
      - projected: (N, n_components) array in PCA space
      - explained_variance_ratio: variance explained by each component
    """
    X = np.array(data_array, dtype=float)
    # 1. Center the data
    X_centered = X - X.mean(axis=0)
    # 2. Covariance matrix
    cov = np.cov(X_centered, rowvar=False)
    # 3. Eigen decomposition
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    # 4. Sort by descending eigenvalue
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    # 5. Project onto top-n components
    components = eigenvectors[:, :n_components]
    projected = X_centered @ components
    # 6. Explained variance ratio
    total_var = eigenvalues.sum()
    evr = (eigenvalues[:n_components] / total_var * 100).round(1).tolist()
    return projected.tolist(), evr

def project_centroids_pca(centroids, data_array, n_components=2):
    """Project centroid coordinates into PCA space."""
    X = np.array(data_array, dtype=float)
    X_mean = X.mean(axis=0)
    X_centered = X - X_mean
    cov = np.cov(X_centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    order = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, order]
    components = eigenvectors[:, :n_components]
    cent_array = np.array(centroids, dtype=float)
    cent_centered = cent_array - X_mean
    return (cent_centered @ components).tolist()


# ══════════════════════════════════════════════════════════════
#  ANALYTICS HELPERS — Cluster Insights
# ══════════════════════════════════════════════════════════════

def compute_cluster_insights(df_raw, labels, cluster_names, n_clusters):
    """
    Compute per-cluster statistics on original (unscaled) features.
    Returns list of dicts with mean Age, Family_Size, top Profession, size %.
    """
    df_raw = df_raw.copy()
    df_raw['_cluster'] = labels
    total = len(df_raw)
    insights = []
    for i in range(n_clusters):
        grp = df_raw[df_raw['_cluster'] == i]
        size = len(grp)
        mean_age = round(grp['Age'].mean(), 1) if size > 0 else 0
        mean_family = round(grp['Family_Size'].mean(), 1) if size > 0 else 0
        # Top profession by frequency
        top_prof = grp['Profession'].mode()[0] if size > 0 else "N/A"
        pct = round(size / total * 100, 1)
        insights.append({
            "name": cluster_names[i],
            "size": size,
            "pct": pct,
            "mean_age": mean_age,
            "mean_family": mean_family,
            "top_profession": top_prof,
        })
    return insights


# ══════════════════════════════════════════════════════════════
#  FLASK ROUTE
# ══════════════════════════════════════════════════════════════

@app.route("/", methods=["GET", "POST"])
def index():
    K = 3
    cluster_names = ["Explorers", "Achievers", "Pillars"]

    # ── Load & prepare data ─────────────────────────────────
    df_raw = pd.read_csv("customer.csv")
    df_raw = df_raw[['Age', 'Gender', 'Profession', 'Family_Size']].dropna()

    # Apply production-safe encoding
    df_enc = pd.DataFrame({
        'Age':         df_raw['Age'].astype(float),
        'Gender':      df_raw['Gender'].map(encode_gender).astype(float),
        'Profession':  df_raw['Profession'].map(encode_profession).astype(float),
        'Family_Size': df_raw['Family_Size'].astype(float),
    })

    # Scale features
    scaled_df, mins, maxs = min_max_scaling(df_enc)
    data = scaled_df.values.tolist()

    # Run custom K-Means
    centroids, clusters, labels = kmeans(data, K)
    cluster_sizes = [len(c) for c in clusters]
    total = sum(cluster_sizes)

    # ── PCA (numpy-only) ────────────────────────────────────
    pca_points, evr = manual_pca(data, n_components=2)
    pca_centroids  = project_centroids_pca(centroids, data, n_components=2)

    # ── Cluster insights ────────────────────────────────────
    insights = compute_cluster_insights(df_raw, labels, cluster_names, K)

    # ── Summary stats ───────────────────────────────────────
    summary = {
        "total_customers": total,
        "mean_age":        round(df_raw['Age'].mean(), 1),
        "mean_family":     round(df_raw['Family_Size'].mean(), 1),
        "n_professions":   df_raw['Profession'].nunique(),
    }

    # ── Scatter data (Age vs Family_Size, original scale) ───
    scatter_age    = df_raw['Age'].tolist()
    scatter_family = df_raw['Family_Size'].tolist()
    scatter_prof   = df_raw['Profession'].map(encode_profession).tolist()

    # ── Centroid originals (inverse-scale for display) ──────
    #    We'll pass raw centroids (scaled) and let JS use the
    #    Age/Family_Size axes from original data for the 2D scatter.
    #    For centroids on 2D scatter, compute mean per cluster.
    centroid_display = []
    for i in range(K):
        idx = [j for j, l in enumerate(labels) if l == i]
        if idx:
            c_age    = round(sum(df_raw['Age'].iloc[j]         for j in idx) / len(idx), 1)
            c_family = round(sum(df_raw['Family_Size'].iloc[j] for j in idx) / len(idx), 1)
            c_prof   = round(sum(scatter_prof[j]               for j in idx) / len(idx), 1)
        else:
            c_age = c_family = c_prof = 0
        centroid_display.append({"x": c_age, "y": c_family, "z": c_prof, "name": cluster_names[i]})

    # ── Prediction ──────────────────────────────────────────
    new_cluster = None
    age_val = exp_val = family_val = prof_val = ""

    if request.method == "POST":
        age_val    = request.form.get("age", "")
        exp_val    = request.form.get("gender", "")
        prof_val   = request.form.get("profession", "")
        family_val = request.form.get("family", "")
        try:
            age    = float(age_val)
            gender = encode_gender(exp_val)
            prof   = encode_profession(prof_val)
            family = float(family_val)
            new_point  = [age, gender, prof, family]
            scaled_new = scale_new_point(new_point, mins, maxs)
            dists      = [euclidean_distance(scaled_new, c) for c in centroids]
            new_cluster = dists.index(min(dists))
        except Exception:
            new_cluster = None

    return render_template_string(
        TEMPLATE,
        cluster_sizes=cluster_sizes,
        cluster_names=cluster_names,
        total=total,
        new_cluster=new_cluster,
        age_val=age_val,
        gender_val=exp_val,
        prof_val=prof_val,
        family_val=family_val,
        insights=insights,
        summary=summary,
        scatter_age=scatter_age,
        scatter_family=scatter_family,
        scatter_prof=scatter_prof,
        scatter_labels=labels,
        centroid_display=centroid_display,
        pca_points=pca_points,
        pca_centroids=pca_centroids,
        pca_evr=evr,
        professions=sorted(PROFESSION_MAP.keys()),
    )


# ══════════════════════════════════════════════════════════════
#  HTML TEMPLATE
# ══════════════════════════════════════════════════════════════

TEMPLATE = """<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>CohortAI — Customer Intelligence Platform</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,300;9..144,400;9..144,600&family=DM+Mono:wght@400;500&family=Outfit:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
/* ═══════════════════════════════════════════════
   TOKENS & THEMES
═══════════════════════════════════════════════ */
:root {
  --r: 14px;
  --r-lg: 20px;
  --r-xl: 28px;
  --tr: 0.26s cubic-bezier(0.4,0,0.2,1);
  --c0: #22d3ee;   /* cyan   — Explorers  */
  --c1: #fb923c;   /* amber  — Achievers  */
  --c2: #a78bfa;   /* violet — Pillars    */
  --c0s: rgba(34,211,238,0.12);
  --c1s: rgba(251,146,60,0.12);
  --c2s: rgba(167,139,250,0.12);
  --c0b: rgba(34,211,238,0.28);
  --c1b: rgba(251,146,60,0.28);
  --c2b: rgba(167,139,250,0.28);
}
[data-theme="dark"] {
  --bg:     #060911;
  --bg2:    #0b0f1a;
  --sur:    #0f1420;
  --sur2:   #161d2e;
  --sur3:   #1d2640;
  --bd:     rgba(255,255,255,0.06);
  --bd2:    rgba(255,255,255,0.11);
  --tx:     #e4eaf8;
  --tx2:    #7a8aaa;
  --tx3:    #3d4d66;
  --nav:    rgba(6,9,17,0.82);
  --sh:     0 4px 32px rgba(0,0,0,0.55);
  --sh2:    0 8px 48px rgba(0,0,0,0.7);
  --pl-bg:  #0f1420;
  --pl-paper: #0f1420;
}
[data-theme="light"] {
  --bg:     #f0f4f8;
  --bg2:    #e8ecf2;
  --sur:    #ffffff;
  --sur2:   #f7f9fc;
  --sur3:   #eef1f6;
  --bd:     rgba(0,0,0,0.07);
  --bd2:    rgba(0,0,0,0.13);
  --tx:     #0d1526;
  --tx2:    #4a5870;
  --tx3:    #9aa5b8;
  --nav:    rgba(240,244,248,0.88);
  --sh:     0 2px 20px rgba(0,0,0,0.07);
  --sh2:    0 6px 36px rgba(0,0,0,0.12);
  --pl-bg:  #ffffff;
  --pl-paper: #ffffff;
}
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
html { scroll-behavior: smooth; }
body {
  font-family: 'Outfit', system-ui, sans-serif;
  background: var(--bg);
  color: var(--tx);
  min-height: 100vh;
  transition: background var(--tr), color var(--tr);
  -webkit-font-smoothing: antialiased;
  overflow-x: hidden;
}

/* ═══ AMBIENT BACKGROUND ═══ */
.ambient {
  position: fixed; inset: 0; z-index: 0; pointer-events: none; overflow: hidden;
}
.ambient-blob {
  position: absolute; border-radius: 50%; filter: blur(110px);
  transition: opacity var(--tr);
}
[data-theme="dark"] .a1 { opacity:.6; width:600px;height:600px;top:-200px;left:-150px;
  background:radial-gradient(circle,rgba(34,211,238,.05),transparent 70%); }
[data-theme="dark"] .a2 { opacity:.6; width:500px;height:500px;bottom:-100px;right:-100px;
  background:radial-gradient(circle,rgba(167,139,250,.06),transparent 70%); }
[data-theme="dark"] .a3 { opacity:.4; width:400px;height:400px;top:40%;left:40%;
  background:radial-gradient(circle,rgba(251,146,60,.04),transparent 70%); }
[data-theme="light"] .a1,
[data-theme="light"] .a2,
[data-theme="light"] .a3 { opacity:0; }

/* ═══ NAV ═══ */
.nav {
  position: sticky; top: 0; z-index: 200;
  backdrop-filter: blur(20px) saturate(1.8);
  -webkit-backdrop-filter: blur(20px) saturate(1.8);
  background: var(--nav);
  border-bottom: 1px solid var(--bd);
  transition: background var(--tr), border-color var(--tr);
}
.nav-inner {
  max-width: 1280px; margin: 0 auto;
  padding: 0 32px; height: 58px;
  display: flex; align-items: center; justify-content: space-between;
}
.brand { display:flex; align-items:center; gap:10px; text-decoration:none; }
.brand-icon {
  width:32px;height:32px;border-radius:9px;
  background:linear-gradient(135deg,var(--c0),var(--c2));
  display:flex;align-items:center;justify-content:center;font-size:14px;
}
.brand-name {
  font-family:'Fraunces',Georgia,serif;
  font-size:1.15rem;font-weight:600;letter-spacing:-.03em;color:var(--tx);
  transition:color var(--tr);
}
.brand-name sup { font-size:.55rem; color:var(--c0); font-family:'Outfit',sans-serif; vertical-align:super; }
.nav-actions { display:flex;align-items:center;gap:10px; }
.pill {
  font-size:.66rem;font-weight:600;text-transform:uppercase;letter-spacing:.1em;
  color:var(--tx2);background:var(--sur2);border:1px solid var(--bd);
  padding:4px 11px;border-radius:100px;
  transition:all var(--tr);
}
.dot-live {
  display:inline-block;width:6px;height:6px;background:var(--c0);
  border-radius:50%;margin-right:5px;animation:blink 2s ease-in-out infinite;
}
@keyframes blink { 0%,100%{opacity:1}50%{opacity:.35} }
.icon-btn {
  width:34px;height:34px;border-radius:9px;border:1px solid var(--bd);
  background:var(--sur);color:var(--tx2);cursor:pointer;outline:none;
  display:flex;align-items:center;justify-content:center;font-size:15px;
  transition:all var(--tr);
}
.icon-btn:hover { background:var(--sur2);border-color:var(--bd2);transform:scale(1.06); }

/* ═══ LAYOUT ═══ */
.page {
  position:relative;z-index:1;
  max-width:1280px;margin:0 auto;
  padding:52px 32px 96px;
}

/* ═══ HERO ═══ */
.hero { margin-bottom:52px; animation:fadeUp .5s .05s ease both; }
.hero-kicker {
  display:inline-flex;align-items:center;gap:7px;
  font-size:.7rem;font-weight:600;text-transform:uppercase;letter-spacing:.14em;
  color:var(--c0);background:var(--c0s);border:1px solid var(--c0b);
  padding:4px 13px;border-radius:100px;margin-bottom:18px;
}
.hero h1 {
  font-family:'Fraunces',Georgia,serif;
  font-size:clamp(2rem,5vw,3.8rem);
  font-weight:300;letter-spacing:-.04em;line-height:1.08;
  color:var(--tx);margin-bottom:14px;
  transition:color var(--tr);
}
.hero h1 strong { font-weight:600; }
.hero h1 em {
  font-style:italic;
  background:linear-gradient(120deg,var(--c0) 0%,var(--c2) 100%);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;
}
.hero p { color:var(--tx2);font-size:.97rem;font-weight:300;max-width:520px;line-height:1.8; transition:color var(--tr); }

/* ═══ SUMMARY STRIP ═══ */
.summary-strip {
  display:grid;grid-template-columns:repeat(4,1fr);gap:12px;
  margin-bottom:24px;animation:fadeUp .5s .1s ease both;
}
.sum-tile {
  background:var(--sur);border:1px solid var(--bd);border-radius:var(--r);
  padding:16px 18px;box-shadow:var(--sh);transition:all var(--tr);
  display:flex;flex-direction:column;gap:4px;
}
.sum-tile:hover { transform:translateY(-2px);box-shadow:var(--sh2);border-color:var(--bd2); }
.sum-label { font-size:.66rem;text-transform:uppercase;letter-spacing:.12em;font-weight:600;color:var(--tx3); transition:color var(--tr); }
.sum-val {
  font-family:'Fraunces',Georgia,serif;
  font-size:1.9rem;font-weight:600;letter-spacing:-.04em;color:var(--tx);
  transition:color var(--tr);
}
.sum-sub { font-size:.75rem;color:var(--tx2);font-weight:300; transition:color var(--tr); }

/* ═══ STAT CARDS ═══ */
.stats-row {
  display:grid;grid-template-columns:repeat(3,1fr);gap:16px;
  margin-bottom:24px;animation:fadeUp .5s .16s ease both;
}
.stat-card {
  position:relative;overflow:hidden;
  background:var(--sur);border:1px solid var(--bd);
  border-radius:var(--r-xl);padding:26px;
  box-shadow:var(--sh);transition:all var(--tr);
}
.stat-card:hover { transform:translateY(-4px);box-shadow:var(--sh2); }
.stat-card:nth-child(1):hover { border-color:rgba(34,211,238,.3); }
.stat-card:nth-child(2):hover { border-color:rgba(251,146,60,.3); }
.stat-card:nth-child(3):hover { border-color:rgba(167,139,250,.3); }
.stat-card::before {
  content:'';position:absolute;top:0;left:0;right:0;height:1px;
}
.stat-card:nth-child(1)::before { background:linear-gradient(90deg,var(--c0),transparent 60%); }
.stat-card:nth-child(2)::before { background:linear-gradient(90deg,var(--c1),transparent 60%); }
.stat-card:nth-child(3)::before { background:linear-gradient(90deg,var(--c2),transparent 60%); }
.stat-card::after {
  content:'';position:absolute;bottom:-50px;right:-50px;
  width:150px;height:150px;border-radius:50%;pointer-events:none;
}
.stat-card:nth-child(1)::after { background:radial-gradient(circle,var(--c0s),transparent 70%); }
.stat-card:nth-child(2)::after { background:radial-gradient(circle,var(--c1s),transparent 70%); }
.stat-card:nth-child(3)::after { background:radial-gradient(circle,var(--c2s),transparent 70%); }
.sc-top { display:flex;align-items:center;justify-content:space-between;margin-bottom:14px; }
.sc-icon { width:36px;height:36px;border-radius:10px;display:flex;align-items:center;justify-content:center;font-size:17px; }
.stat-card:nth-child(1) .sc-icon { background:var(--c0s); }
.stat-card:nth-child(2) .sc-icon { background:var(--c1s); }
.stat-card:nth-child(3) .sc-icon { background:var(--c2s); }
.sc-badge { font-size:.63rem;font-weight:700;text-transform:uppercase;letter-spacing:.1em;padding:3px 9px;border-radius:100px; }
.stat-card:nth-child(1) .sc-badge { color:var(--c0);background:var(--c0s); }
.stat-card:nth-child(2) .sc-badge { color:var(--c1);background:var(--c1s); }
.stat-card:nth-child(3) .sc-badge { color:var(--c2);background:var(--c2s); }
.sc-num {
  font-family:'Fraunces',Georgia,serif;
  font-size:3rem;font-weight:600;letter-spacing:-.06em;line-height:1;
  margin-bottom:4px;
}
.stat-card:nth-child(1) .sc-num { color:var(--c0); }
.stat-card:nth-child(2) .sc-num { color:var(--c1); }
.stat-card:nth-child(3) .sc-num { color:var(--c2); }
.sc-name { font-size:.95rem;font-weight:600;color:var(--tx);margin-bottom:3px;transition:color var(--tr); }
.sc-pct { font-size:.78rem;color:var(--tx2);font-weight:300;transition:color var(--tr); }
.sc-bar { margin-top:16px;height:3px;background:var(--sur3);border-radius:99px;overflow:hidden; }
.sc-fill { height:100%;border-radius:99px;transition:width 1.4s cubic-bezier(.4,0,.2,1); width:0%; }
.stat-card:nth-child(1) .sc-fill { background:var(--c0); }
.stat-card:nth-child(2) .sc-fill { background:var(--c1); }
.stat-card:nth-child(3) .sc-fill { background:var(--c2); }

/* ═══ SECTION CARDS ═══ */
.card {
  background:var(--sur);border:1px solid var(--bd);
  border-radius:var(--r-xl);padding:30px;
  box-shadow:var(--sh);transition:all var(--tr);
}
.ch { margin-bottom:24px; }
.ch-ey { font-size:.67rem;text-transform:uppercase;letter-spacing:.14em;font-weight:600;color:var(--tx3);margin-bottom:6px;transition:color var(--tr); }
.ch-ti {
  font-family:'Fraunces',Georgia,serif;
  font-size:1.35rem;font-weight:400;letter-spacing:-.02em;color:var(--tx);
  margin-bottom:3px;transition:color var(--tr);
}
.ch-su { font-size:.82rem;color:var(--tx2);font-weight:300;transition:color var(--tr); }

/* ═══ INSIGHTS GRID ═══ */
.insights-section { margin-bottom:24px; animation:fadeUp .5s .22s ease both; }
.insights-grid { display:grid;grid-template-columns:repeat(3,1fr);gap:16px; }
.insight-card {
  background:var(--sur);border:1px solid var(--bd);
  border-radius:var(--r-lg);padding:22px;
  box-shadow:var(--sh);transition:all var(--tr);
  position:relative;overflow:hidden;
}
.insight-card:hover { transform:translateY(-3px);box-shadow:var(--sh2); }
.ic-head { display:flex;align-items:center;gap:10px;margin-bottom:18px; }
.ic-dot { width:10px;height:10px;border-radius:50%;flex-shrink:0; }
.ic-name { font-weight:600;font-size:.95rem;color:var(--tx);transition:color var(--tr); }
.ic-rows { display:flex;flex-direction:column;gap:10px; }
.ic-row { display:flex;justify-content:space-between;align-items:center; }
.ic-row-label { font-size:.78rem;color:var(--tx2);font-weight:400;transition:color var(--tr); }
.ic-row-val {
  font-family:'DM Mono',monospace;
  font-size:.82rem;font-weight:500;color:var(--tx);transition:color var(--tr);
}
.ic-pct-bar { margin-top:14px;height:2px;background:var(--sur3);border-radius:99px;overflow:hidden; }
.ic-pct-fill { height:100%;border-radius:99px;transition:width 1.6s cubic-bezier(.4,0,.2,1);width:0%; }
.ic-footer { margin-top:12px;padding-top:12px;border-top:1px solid var(--bd); }
.ic-prof { font-size:.75rem;color:var(--tx2);transition:color var(--tr); }
.ic-prof strong { color:var(--tx);font-weight:500; transition:color var(--tr); }

/* ═══ PREDICT FORM ═══ */
.predict-section { margin-bottom:24px; animation:fadeUp .5s .28s ease both; }
.form-grid { display:grid;grid-template-columns:1fr 1fr 1fr 1fr auto;gap:12px;align-items:end; }
.ff { display:flex;flex-direction:column;gap:7px; }
.ff label { font-size:.68rem;text-transform:uppercase;letter-spacing:.12em;font-weight:600;color:var(--tx2);transition:color var(--tr); }
.ff input, .ff select {
  background:var(--bg2);border:1px solid var(--bd);border-radius:var(--r);
  color:var(--tx);font-family:'Outfit',sans-serif;font-size:.92rem;font-weight:400;
  padding:10px 14px;outline:none;width:100%;
  transition:all var(--tr);-webkit-appearance:none;appearance:none;
}
.ff select { cursor:pointer; background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='8' viewBox='0 0 12 8'%3E%3Cpath d='M1 1l5 5 5-5' stroke='%237a8aaa' stroke-width='1.5' fill='none' stroke-linecap='round'/%3E%3C/svg%3E"); background-repeat:no-repeat;background-position:right 12px center;padding-right:32px; }
.ff input::placeholder { color:var(--tx3); }
.ff input:focus, .ff select:focus {
  border-color:var(--c0);
  box-shadow:0 0 0 3px var(--c0s);
  background:var(--sur);
}
.submit-btn {
  background:linear-gradient(135deg,var(--c0) 0%,#7c3aed 100%);
  border:none;border-radius:var(--r);color:#fff;cursor:pointer;
  font-family:'Outfit',sans-serif;font-size:.88rem;font-weight:600;
  letter-spacing:-.01em;padding:10px 26px;white-space:nowrap;
  transition:all .2s ease;
  box-shadow:0 4px 16px rgba(34,211,238,.3);
}
.submit-btn:hover { transform:translateY(-2px);box-shadow:0 6px 24px rgba(34,211,238,.45); }
.submit-btn:active { transform:none; }
.result-wrap { margin-top:22px;animation:slideUp .38s cubic-bezier(.175,.885,.32,1.275) both; }
@keyframes slideUp { from{opacity:0;transform:translateY(8px) scale(.98)} to{opacity:1;transform:none} }
.result-card {
  border-radius:var(--r-lg);padding:18px 22px;
  display:flex;align-items:center;gap:18px;border:1px solid;
}
.result-card.c0 { background:var(--c0s);border-color:var(--c0b); }
.result-card.c1 { background:var(--c1s);border-color:var(--c1b); }
.result-card.c2 { background:var(--c2s);border-color:var(--c2b); }
.rc-emoji { width:48px;height:48px;border-radius:13px;display:flex;align-items:center;justify-content:center;font-size:22px;flex-shrink:0; }
.c0 .rc-emoji { background:rgba(34,211,238,.18); }
.c1 .rc-emoji { background:rgba(251,146,60,.18); }
.c2 .rc-emoji { background:rgba(167,139,250,.18); }
.rc-label { font-size:.66rem;text-transform:uppercase;letter-spacing:.14em;color:var(--tx2);font-weight:600;margin-bottom:3px;transition:color var(--tr); }
.rc-name { font-family:'Fraunces',Georgia,serif;font-size:1.6rem;font-weight:600;letter-spacing:-.03em;line-height:1; }
.c0 .rc-name { color:var(--c0); }
.c1 .rc-name { color:var(--c1); }
.c2 .rc-name { color:var(--c2); }
.rc-desc { font-size:.82rem;color:var(--tx2);margin-top:2px;font-weight:300;transition:color var(--tr); }
.rc-chip { margin-left:auto;font-size:.7rem;font-weight:700;padding:5px 13px;border-radius:100px;flex-shrink:0; }
.c0 .rc-chip { background:var(--c0s);color:var(--c0); }
.c1 .rc-chip { background:var(--c1s);color:var(--c1); }
.c2 .rc-chip { background:var(--c2s);color:var(--c2); }

/* ═══ CHARTS ═══ */
.charts-2col { display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-bottom:20px; }
.charts-2col-wide { display:grid;grid-template-columns:5fr 7fr;gap:20px;margin-bottom:20px; }
.chart-section { animation:fadeUp .5s .34s ease both; }
.chart-section-b { animation:fadeUp .5s .40s ease both; }
.chart-section-c { animation:fadeUp .5s .46s ease both; }
.chart-section-d { animation:fadeUp .5s .52s ease both; }
.pca-badge {
  display:inline-flex;align-items:center;gap:6px;
  font-family:'DM Mono',monospace;font-size:.68rem;
  color:var(--c2);background:var(--c2s);border:1px solid var(--c2b);
  padding:3px 10px;border-radius:100px;margin-top:8px;
}

/* Donut legend */
.dlegend { display:flex;flex-direction:column;gap:8px;margin-top:20px; }
.dl-item { display:flex;align-items:center;gap:10px;padding:9px 12px;border-radius:var(--r);background:var(--sur2);border:1px solid var(--bd);transition:all var(--tr); }
.dl-item:hover { border-color:var(--bd2);transform:translateX(3px); }
.dl-dot { width:9px;height:9px;border-radius:50%;flex-shrink:0; }
.dl-name { font-size:.85rem;font-weight:500;flex:1;color:var(--tx);transition:color var(--tr); }
.dl-val { font-family:'DM Mono',monospace;font-size:.78rem;color:var(--tx2);transition:color var(--tr); }

/* ═══ FOOTER ═══ */
footer { text-align:center;margin-top:60px;color:var(--tx3);font-size:.75rem;font-weight:400;letter-spacing:.04em;animation:fadeUp .5s .58s ease both;transition:color var(--tr); }
footer a { color:var(--tx2);text-decoration:none; }

/* ═══ ANIMATIONS ═══ */
@keyframes fadeUp { from{opacity:0;transform:translateY(16px)} to{opacity:1;transform:none} }

/* ═══ RESPONSIVE ═══ */
@media(max-width:1024px) {
  .charts-2col,.charts-2col-wide { grid-template-columns:1fr; }
}
@media(max-width:800px) {
  .stats-row,.insights-grid,.summary-strip { grid-template-columns:1fr; }
  .form-grid { grid-template-columns:1fr 1fr; }
  .submit-btn { grid-column:1/-1; }
  .page { padding:32px 16px 60px; }
}
@media(max-width:480px) {
  .form-grid { grid-template-columns:1fr; }
}
</style>
</head>
<body>
<!-- Ambient blobs -->
<div class="ambient">
  <div class="ambient-blob a1"></div>
  <div class="ambient-blob a2"></div>
  <div class="ambient-blob a3"></div>
</div>

<!-- NAV -->
<nav class="nav">
  <div class="nav-inner">
    <a class="brand" href="#">
      <div class="brand-icon">◎</div>
      <div class="brand-name">CohortAI<sup>beta</sup></div>
    </a>
    <div class="nav-actions">
      <div class="pill"><span class="dot-live"></span>K-Means · Live</div>
      <button class="icon-btn" id="themeBtn" title="Toggle theme">🌙</button>
    </div>
  </div>
</nav>

<div class="page">

  <!-- HERO -->
  <div class="hero">
    <div class="hero-kicker"><span class="dot-live"></span>Production Analytics</div>
    <h1>Customer <em>Segmentation</em><br><strong>Intelligence Platform</strong></h1>
    <p>K-Means clustering built from scratch. PCA projection, 3D visualization, and real-time prediction — zero ML library dependencies.</p>
  </div>

  <!-- SUMMARY STRIP -->
  <div class="summary-strip">
    <div class="sum-tile">
      <div class="sum-label">Total Customers</div>
      <div class="sum-val" id="sumTotal" data-v="{{ summary.total_customers }}">0</div>
      <div class="sum-sub">Active dataset records</div>
    </div>
    <div class="sum-tile">
      <div class="sum-label">Mean Age</div>
      <div class="sum-val">{{ summary.mean_age }}<span style="font-size:1rem;"> yrs</span></div>
      <div class="sum-sub">Across all segments</div>
    </div>
    <div class="sum-tile">
      <div class="sum-label">Mean Family Size</div>
      <div class="sum-val">{{ summary.mean_family }}</div>
      <div class="sum-sub">Household average</div>
    </div>
    <div class="sum-tile">
      <div class="sum-label">Professions</div>
      <div class="sum-val">{{ summary.n_professions }}</div>
      <div class="sum-sub">Distinct categories</div>
    </div>
  </div>

  <!-- STAT CARDS -->
  <div class="stats-row">
    {% set icons3 = ['🌊','⚡','🏔️'] %}
    {% for i in range(3) %}
    <div class="stat-card">
      <div class="sc-top">
        <div class="sc-icon">{{ icons3[i] }}</div>
        <div class="sc-badge">Segment {{ i }}</div>
      </div>
      <div class="sc-num" data-v="{{ cluster_sizes[i] }}" id="sn{{ i }}">0</div>
      <div class="sc-name">{{ cluster_names[i] }}</div>
      <div class="sc-pct">{{ ((cluster_sizes[i] / total) * 100) | round(1) }}% of base</div>
      <div class="sc-bar">
        <div class="sc-fill" id="sf{{ i }}"
          data-p="{{ ((cluster_sizes[i] / total) * 100) | round(1) }}"></div>
      </div>
    </div>
    {% endfor %}
  </div>

  <!-- CLUSTER INSIGHTS -->
  <div class="insights-section">
    <div class="ch" style="margin-bottom:16px;">
      <div class="ch-ey">Cluster Intelligence</div>
      <div class="ch-ti">Segment Insights</div>
      <div class="ch-su">Per-cluster demographic analytics computed on original unscaled features</div>
    </div>
    <div class="insights-grid">
      {% set icolors = ['var(--c0)','var(--c1)','var(--c2)'] %}
      {% set idescs = [
        'Young, dynamic, exploratory',
        'Career-focused, growing family',
        'Established, high-value household'
      ] %}
      {% for ins in insights %}
      <div class="insight-card">
        <div class="ic-head">
          <div class="ic-dot" style="background:{{ icolors[loop.index0] }};box-shadow:0 0 8px {{ icolors[loop.index0] }};"></div>
          <div class="ic-name">{{ ins.name }}</div>
        </div>
        <div class="ic-rows">
          <div class="ic-row">
            <div class="ic-row-label">Mean Age</div>
            <div class="ic-row-val">{{ ins.mean_age }} yrs</div>
          </div>
          <div class="ic-row">
            <div class="ic-row-label">Mean Family Size</div>
            <div class="ic-row-val">{{ ins.mean_family }}</div>
          </div>
          <div class="ic-row">
            <div class="ic-row-label">Segment Size</div>
            <div class="ic-row-val">{{ ins.size }} ({{ ins.pct }}%)</div>
          </div>
        </div>
        <div class="ic-pct-bar">
          <div class="ic-pct-fill"
            data-p="{{ ins.pct }}"
            style="background:{{ icolors[loop.index0] }};"></div>
        </div>
        <div class="ic-footer">
          <div class="ic-prof">Top Profession: <strong>{{ ins.top_profession }}</strong></div>
        </div>
      </div>
      {% endfor %}
    </div>
  </div>

  <!-- PREDICT FORM -->
  <div class="card predict-section">
    <div class="ch">
      <div class="ch-ey">Real-time Classifier</div>
      <div class="ch-ti">Predict Customer Segment</div>
      <div class="ch-su">Enter demographic details to instantly classify a new customer using the trained K-Means model.</div>
    </div>
    <form method="POST">
      <div class="form-grid">
        <div class="ff">
          <label>Age</label>
          <input type="number" step="any" name="age" placeholder="e.g. 34" value="{{ age_val }}" required>
        </div>
        <div class="ff">
          <label>Gender</label>
          <select name="gender" required>
            <option value="">Select gender</option>
            <option value="Male" {% if gender_val=='Male' %}selected{% endif %}>Male</option>
            <option value="Female" {% if gender_val=='Female' %}selected{% endif %}>Female</option>
          </select>
        </div>
        <div class="ff">
          <label>Profession</label>
          <select name="profession" required>
            <option value="">Select profession</option>
            {% for p in professions %}
            <option value="{{ p }}" {% if prof_val==p %}selected{% endif %}>{{ p }}</option>
            {% endfor %}
          </select>
        </div>
        <div class="ff">
          <label>Family Size</label>
          <input type="number" step="any" name="family" placeholder="e.g. 4" value="{{ family_val }}" required>
        </div>
        <button class="submit-btn" type="submit">Classify →</button>
      </div>
    </form>

    {% if new_cluster is not none %}
    {% set rdescs = [
      'Young & dynamic, exploring new opportunities',
      'Career-focused professional, growing household',
      'Established, loyal — high lifetime value'
    ] %}
    {% set remojis = ['🌊','⚡','🏔️'] %}
    <div class="result-wrap">
      <div class="result-card c{{ new_cluster }}">
        <div class="rc-emoji">{{ remojis[new_cluster] }}</div>
        <div>
          <div class="rc-label">Classified as</div>
          <div class="rc-name">{{ cluster_names[new_cluster] }}</div>
          <div class="rc-desc">{{ rdescs[new_cluster] }}</div>
        </div>
        <div class="rc-chip">Cluster {{ new_cluster }}</div>
      </div>
    </div>
    {% endif %}
  </div>

  <!-- CHARTS ROW 1: Donut + Bar -->
  <div class="charts-2col-wide chart-section">
    <div class="card">
      <div class="ch">
        <div class="ch-ey">Distribution</div>
        <div class="ch-ti">Segment Share</div>
        <div class="ch-su">Proportional breakdown by cluster</div>
      </div>
      <div style="display:flex;justify-content:center;padding:8px 0;">
        <canvas id="donutChart" style="max-width:220px;max-height:220px;"></canvas>
      </div>
      <div class="dlegend">
        {% set dcolors = ['var(--c0)','var(--c1)','var(--c2)'] %}
        {% for i in range(3) %}
        <div class="dl-item">
          <div class="dl-dot" style="background:{{ dcolors[i] }};box-shadow:0 0 6px {{ dcolors[i] }};"></div>
          <div class="dl-name">{{ cluster_names[i] }}</div>
          <div class="dl-val">{{ cluster_sizes[i] }} · {{ ((cluster_sizes[i]/total)*100)|round(1) }}%</div>
        </div>
        {% endfor %}
      </div>
    </div>
    <div class="card">
      <div class="ch">
        <div class="ch-ey">Headcount</div>
        <div class="ch-ti">Customer Count by Segment</div>
        <div class="ch-su">Absolute size comparison with gradient fill</div>
      </div>
      <canvas id="barChart" style="max-height:320px;"></canvas>
    </div>
  </div>

  <!-- CHARTS ROW 2: 2D Scatter with Centroids + PCA -->
  <div class="charts-2col chart-section-b">
    <div class="card">
      <div class="ch">
        <div class="ch-ey">Cluster Map</div>
        <div class="ch-ti">Age × Family Size</div>
        <div class="ch-su">Scatter with ✦ centroid markers</div>
      </div>
      <canvas id="scatterChart" style="max-height:360px;"></canvas>
    </div>
    <div class="card chart-section-c">
      <div class="ch">
        <div class="ch-ey">Dimensionality Reduction</div>
        <div class="ch-ti">PCA Projection (2D)</div>
        <div class="ch-su">4-feature space reduced via manual NumPy PCA</div>
      </div>
      <div class="pca-badge">
        PC1 {{ pca_evr[0] }}% variance &nbsp;|&nbsp; PC2 {{ pca_evr[1] }}% variance
      </div>
      <canvas id="pcaChart" style="max-height:320px;margin-top:16px;"></canvas>
    </div>
  </div>

  <!-- 3D PLOTLY CHART -->
  <div class="card chart-section-d" style="margin-bottom:20px;">
    <div class="ch">
      <div class="ch-ey">3D Interactive Visualization</div>
      <div class="ch-ti">Age · Family Size · Profession Space</div>
      <div class="ch-su">Rotate · Zoom · Hover — powered by Plotly.js · Color-coded by segment</div>
    </div>
    <div id="plot3d" style="height:520px;width:100%;border-radius:12px;overflow:hidden;"></div>
  </div>

</div><!-- /page -->

<footer>
  CohortAI &mdash; Custom K-Means · NumPy PCA · Zero sklearn dependencies &nbsp;·&nbsp;
  <a href="#">Documentation</a>
</footer>

<!-- ═══════════════════════════════════════════════════════
     JAVASCRIPT
════════════════════════════════════════════════════════ -->
<script>
/* ── THEME TOGGLE ───────────────────────────────────── */
const html = document.documentElement;
const themeBtn = document.getElementById('themeBtn');
let dark = localStorage.getItem('theme') !== 'light';
html.setAttribute('data-theme', dark ? 'dark' : 'light');
themeBtn.textContent = dark ? '🌙' : '☀️';
themeBtn.addEventListener('click', () => {
  dark = !dark;
  html.setAttribute('data-theme', dark ? 'dark' : 'light');
  themeBtn.textContent = dark ? '🌙' : '☀️';
  localStorage.setItem('theme', dark ? 'dark' : 'light');
  syncCharts();
  render3D();
});

/* ── COUNTER ANIMATION ──────────────────────────────── */
function countUp(el, target, ms = 1100) {
  let s = null;
  const step = ts => {
    if (!s) s = ts;
    const t = Math.min((ts - s) / ms, 1);
    el.textContent = Math.round((1 - Math.pow(1 - t, 3)) * target);
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}
['sn0','sn1','sn2'].forEach(id => {
  const el = document.getElementById(id);
  if (el) countUp(el, +el.dataset.v);
});
const sumEl = document.getElementById('sumTotal');
if (sumEl) countUp(sumEl, +sumEl.dataset.v);

/* ── PROGRESS / INSIGHT BARS ────────────────────────── */
setTimeout(() => {
  document.querySelectorAll('[id^="sf"]').forEach(el => { el.style.width = el.dataset.p + '%'; });
  document.querySelectorAll('.ic-pct-fill').forEach(el => { el.style.width = el.dataset.p + '%'; });
}, 400);

/* ── DATA FROM FLASK ────────────────────────────────── */
const sizes   = {{ cluster_sizes }};
const total   = {{ total }};
const names   = {{ cluster_names | tojson }};
const scAges  = {{ scatter_age }};
const scFam   = {{ scatter_family }};
const scProf  = {{ scatter_prof }};
const scLabels= {{ scatter_labels }};
const cents   = {{ centroid_display | tojson }};
const pcaPts  = {{ pca_points }};
const pcaCents= {{ pca_centroids }};

/* ── CHART THEME HELPERS ────────────────────────────── */
const C = ['#22d3ee','#fb923c','#a78bfa'];
const CS= ['rgba(34,211,238,.14)','rgba(251,146,60,.14)','rgba(167,139,250,.14)'];

function gv(v) { return getComputedStyle(html).getPropertyValue(v).trim(); }
function tt() {
  const d = dark;
  return {
    backgroundColor: d ? '#161d2e' : '#ffffff',
    titleColor: d ? '#e4eaf8' : '#0d1526',
    bodyColor: d ? '#e4eaf8' : '#0d1526',
    borderColor: d ? 'rgba(255,255,255,.1)' : 'rgba(0,0,0,.1)',
    borderWidth: 1,
    padding: {top:10,right:14,bottom:10,left:14},
    cornerRadius: 10,
    caretSize: 4,
    titleFont: {weight:'600',size:12},
    bodyFont: {size:11,weight:'300'},
  };
}
function scaleOpts() {
  const gc = dark ? 'rgba(255,255,255,.04)' : 'rgba(0,0,0,.04)';
  const tc = dark ? '#3d4d66' : '#9aa5b8';
  return { gc, tc };
}

Chart.defaults.font.family = "'Outfit', system-ui, sans-serif";
Chart.defaults.font.size = 12;

/* ── DONUT CHART ────────────────────────────────────── */
const donutChart = new Chart(document.getElementById('donutChart'), {
  type: 'doughnut',
  data: {
    labels: names,
    datasets: [{
      data: sizes,
      backgroundColor: CS,
      borderColor: C,
      borderWidth: 2.5,
      hoverBackgroundColor: C.map(c => c + '30'),
      hoverBorderWidth: 3,
    }]
  },
  options: {
    cutout: '74%',
    animation: { animateRotate: true, duration: 1200, easing: 'easeInOutQuart' },
    plugins: {
      legend: { display: false },
      tooltip: { ...tt(), callbacks: {
        label: ctx => `  ${ctx.label}: ${ctx.raw} (${((ctx.raw/total)*100).toFixed(1)}%)`
      }}
    }
  }
});

/* ── BAR CHART ──────────────────────────────────────── */
const barCtx = document.getElementById('barChart').getContext('2d');
function makeGrad(color) {
  const g = barCtx.createLinearGradient(0, 0, 0, 320);
  g.addColorStop(0, color + 'cc');
  g.addColorStop(1, color + '22');
  return g;
}
const barChart = new Chart(barCtx, {
  type: 'bar',
  data: {
    labels: names,
    datasets: [{
      data: sizes,
      backgroundColor: C.map(makeGrad),
      borderColor: C,
      borderWidth: 1.5,
      borderRadius: 12,
      borderSkipped: false,
      hoverBackgroundColor: C.map(c => c + 'aa'),
    }]
  },
  options: {
    animation: { duration: 1100, easing: 'easeInOutQuart', delay: ctx => ctx.dataIndex * 120 },
    plugins: {
      legend: { display: false },
      tooltip: { ...tt(), callbacks: {
        label: ctx => `  ${ctx.raw} customers — ${((ctx.raw/total)*100).toFixed(1)}%`
      }}
    },
    scales: {
      x: { grid: { color: scaleOpts().gc }, border: { display: false }, ticks: { color: scaleOpts().tc } },
      y: { grid: { color: scaleOpts().gc }, border: { display: false }, beginAtZero: true, ticks: { color: scaleOpts().tc } }
    }
  }
});

/* ── 2D SCATTER WITH CENTROIDS ──────────────────────── */
// Build cluster datasets
const scatterDatasets = [0,1,2].map(ci => ({
  label: names[ci],
  data: scAges.filter((_,i) => scLabels[i] === ci).map((age,_,__,i2) => {
    // rebuild index
    const realIdx = scAges.reduce((acc, _, i) => (scLabels[i] === ci ? [...acc,i] : acc), []);
    return null; // placeholder, rebuilt below
  }),
  backgroundColor: C[ci] + '55',
  borderColor: C[ci],
  borderWidth: 1,
  pointRadius: 4,
  pointHoverRadius: 7,
  pointHoverBackgroundColor: C[ci],
}));
// Rebuild properly
[0,1,2].forEach(ci => {
  scatterDatasets[ci].data = scAges
    .map((age, i) => scLabels[i] === ci ? { x: age, y: scFam[i] } : null)
    .filter(Boolean);
});

// Add centroid datasets
const centroidDatasets = cents.map((c, ci) => ({
  label: `✦ ${c.name} Centroid`,
  data: [{ x: c.x, y: c.y }],
  backgroundColor: C[ci],
  borderColor: '#fff',
  borderWidth: 2,
  pointRadius: 14,
  pointStyle: 'star',
  pointHoverRadius: 17,
  showLine: false,
}));

const scatterChart = new Chart(document.getElementById('scatterChart'), {
  type: 'scatter',
  data: { datasets: [...scatterDatasets, ...centroidDatasets] },
  options: {
    animation: { duration: 900 },
    plugins: {
      legend: {
        position: 'bottom',
        labels: { padding: 18, usePointStyle: true, pointStyleWidth: 9, color: scaleOpts().tc, filter: item => !item.text.includes('✦') }
      },
      tooltip: { ...tt(), callbacks: {
        label: ctx => ctx.dataset.label.includes('✦')
          ? `  Centroid — Age: ${ctx.raw.x}, Family: ${ctx.raw.y}`
          : `  Age: ${ctx.raw.x} · Family: ${ctx.raw.y}`
      }}
    },
    scales: {
      x: { title: { display:true,text:'Age',color:scaleOpts().tc,font:{size:11,weight:'500'} }, grid:{color:scaleOpts().gc}, border:{display:false}, ticks:{color:scaleOpts().tc} },
      y: { title: { display:true,text:'Family Size',color:scaleOpts().tc,font:{size:11,weight:'500'} }, grid:{color:scaleOpts().gc}, border:{display:false}, ticks:{color:scaleOpts().tc} }
    }
  }
});

/* ── PCA CHART ──────────────────────────────────────── */
const pcaDatasets = [0,1,2].map(ci => ({
  label: names[ci],
  data: pcaPts
    .map((pt, i) => scLabels[i] === ci ? { x: pt[0], y: pt[1] } : null)
    .filter(Boolean),
  backgroundColor: C[ci] + '55',
  borderColor: C[ci],
  borderWidth: 1,
  pointRadius: 4,
  pointHoverRadius: 7,
}));
const pcaCentDatasets = pcaCents.map((pc, ci) => ({
  label: `✦ ${names[ci]}`,
  data: [{ x: pc[0], y: pc[1] }],
  backgroundColor: C[ci],
  borderColor: '#fff',
  borderWidth: 2,
  pointRadius: 13,
  pointStyle: 'star',
  pointHoverRadius: 16,
}));
const pcaChart = new Chart(document.getElementById('pcaChart'), {
  type: 'scatter',
  data: { datasets: [...pcaDatasets, ...pcaCentDatasets] },
  options: {
    animation: { duration: 900 },
    plugins: {
      legend: {
        position: 'bottom',
        labels: { padding: 18, usePointStyle: true, pointStyleWidth: 9, color: scaleOpts().tc, filter: item => !item.text.includes('✦') }
      },
      tooltip: { ...tt(), callbacks: {
        label: ctx => ctx.dataset.label.includes('✦')
          ? `  Centroid — PC1: ${ctx.raw.x.toFixed(2)}, PC2: ${ctx.raw.y.toFixed(2)}`
          : `  PC1: ${ctx.raw.x.toFixed(3)} · PC2: ${ctx.raw.y.toFixed(3)}`
      }}
    },
    scales: {
      x: { title:{display:true,text:'PC1',color:scaleOpts().tc,font:{size:11,weight:'500'}}, grid:{color:scaleOpts().gc}, border:{display:false}, ticks:{color:scaleOpts().tc} },
      y: { title:{display:true,text:'PC2',color:scaleOpts().tc,font:{size:11,weight:'500'}}, grid:{color:scaleOpts().gc}, border:{display:false}, ticks:{color:scaleOpts().tc} }
    }
  }
});

/* ── 3D PLOTLY ──────────────────────────────────────── */
function render3D() {
  const d = dark;
  const bg = d ? '#0f1420' : '#ffffff';
  const paper = d ? '#0f1420' : '#ffffff';
  const gridColor = d ? 'rgba(255,255,255,0.07)' : 'rgba(0,0,0,0.08)';
  const fontColor = d ? '#7a8aaa' : '#4a5870';
  const plotColors3D = ['#22d3ee','#fb923c','#a78bfa'];
  const traceNames = names;

  // Cluster point traces
  const traces = [0,1,2].map(ci => {
    const xs = scAges.filter((_,i) => scLabels[i]===ci);
    const ys = scFam.filter((_,i) => scLabels[i]===ci);
    const zs = scProf.filter((_,i) => scLabels[i]===ci);
    const hov = xs.map((_,j) => `Age: ${xs[j]}<br>Family: ${ys[j]}<br>Prof Code: ${zs[j]}<br>Segment: ${traceNames[ci]}`);
    return {
      type: 'scatter3d', mode: 'markers',
      name: traceNames[ci],
      x: xs, y: ys, z: zs,
      hovertemplate: '%{text}<extra></extra>',
      text: hov,
      marker: {
        size: 4.5,
        color: plotColors3D[ci],
        opacity: 0.72,
        line: { color: 'rgba(255,255,255,.15)', width: 0.5 }
      }
    };
  });

  // Centroid traces
  const centTraces = cents.map((c, ci) => ({
    type: 'scatter3d', mode: 'markers+text',
    name: `✦ ${c.name}`,
    x: [c.x], y: [c.y], z: [c.z],
    text: [c.name],
    textposition: 'top center',
    textfont: { color: plotColors3D[ci], size: 11, family: 'Outfit' },
    hovertemplate: `Centroid — ${c.name}<br>Age: ${c.x}<br>Family: ${c.y}<extra></extra>`,
    marker: {
      size: 12,
      color: plotColors3D[ci],
      symbol: 'diamond',
      opacity: 1,
      line: { color: '#fff', width: 2 }
    }
  }));

  const layout = {
    paper_bgcolor: paper,
    plot_bgcolor: paper,
    font: { color: fontColor, family: 'Outfit, sans-serif', size: 11 },
    margin: { l: 0, r: 0, b: 0, t: 0 },
    showlegend: true,
    legend: {
      x: 0.02, y: 0.98, bgcolor: 'rgba(0,0,0,0)',
      font: { color: fontColor, size: 11 },
    },
    scene: {
      bgcolor: bg,
      xaxis: { title: 'Age', gridcolor: gridColor, zerolinecolor: gridColor, titlefont:{color:fontColor} },
      yaxis: { title: 'Family Size', gridcolor: gridColor, zerolinecolor: gridColor, titlefont:{color:fontColor} },
      zaxis: { title: 'Profession Code', gridcolor: gridColor, zerolinecolor: gridColor, titlefont:{color:fontColor} },
      camera: { eye: { x: 1.5, y: 1.5, z: 1.2 } }
    },
  };

  Plotly.react('plot3d', [...traces, ...centTraces], layout, {
    responsive: true,
    displayModeBar: true,
    modeBarButtonsToRemove: ['toImage','sendDataToCloud'],
    displaylogo: false,
  });
}
render3D();

/* ── SYNC CHART COLORS ON THEME CHANGE ─────────────── */
function syncCharts() {
  const { gc, tc } = scaleOpts();
  [barChart, scatterChart, pcaChart].forEach(ch => {
    if (ch.options.scales?.x) {
      ch.options.scales.x.grid.color = gc;
      ch.options.scales.x.ticks.color = tc;
      if (ch.options.scales.x.title) ch.options.scales.x.title.color = tc;
    }
    if (ch.options.scales?.y) {
      ch.options.scales.y.grid.color = gc;
      ch.options.scales.y.ticks.color = tc;
      if (ch.options.scales.y.title) ch.options.scales.y.title.color = tc;
    }
    if (ch.options.plugins?.tooltip) Object.assign(ch.options.plugins.tooltip, tt());
    if (ch.options.plugins?.legend?.labels) ch.options.plugins.legend.labels.color = tc;
    ch.update('none');
  });
}
</script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(debug=True)