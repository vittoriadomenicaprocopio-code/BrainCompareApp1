import os
import glob
import base64
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import stats
from scipy.spatial import ConvexHull
import networkx as nx
from sklearn.metrics import adjusted_rand_score
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    from streamlit_plotly_events import plotly_events
    PLOTLY_EVENTS_AVAILABLE = True
except ImportError:
    PLOTLY_EVENTS_AVAILABLE = False

# --- CONFIGURAZIONE PAGINA ---
st.set_page_config(page_title="Brain Connectivity & Network Alignment App", page_icon="🧠", layout="wide")

# --- GESTIONE SFONDO FISSO A 0.80 DI OPACITÀ (SENZA RIQUADRO DI UPLOAD) ---
APP_DIR = os.path.dirname(os.path.abspath(__file__))
bg_darkness = 0.80

bg_css_image = ""
for fname in os.listdir(APP_DIR):
    if fname.lower().startswith("sfondo_neuroni") and fname.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
        img_path = os.path.join(APP_DIR, fname)
        ext = os.path.splitext(fname)[1].lower().lstrip(".")
        mime = "jpeg" if ext in ("jpg", "jpeg") else ext
        with open(img_path, "rb") as f:
            b64_str = base64.b64encode(f.read()).decode()
        bg_css_image = f'url("data:image/{mime};base64,{b64_str}")'
        break

bg_rule = (
    f'background-image: linear-gradient(rgba(8, 12, 22, {bg_darkness}), rgba(8, 12, 22, {bg_darkness})), {bg_css_image};'
    if bg_css_image else
    "background-color: #0b0f19;"
)

st.markdown(f"""
<style>
    /* Sfondo principale fisso */
    [data-testid="stAppViewContainer"] {{
        {bg_rule}
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
        color: #ffffff !important;
    }}

    /* Forza tutte le scritte generali della web app su sfondo scuro in bianco */
    [data-testid="stAppViewContainer"] h1,
    [data-testid="stAppViewContainer"] h2,
    [data-testid="stAppViewContainer"] h3,
    [data-testid="stAppViewContainer"] h4,
    [data-testid="stAppViewContainer"] p,
    [data-testid="stAppViewContainer"] span,
    [data-testid="stAppViewContainer"] label,
    [data-testid="stAppViewContainer"] div,
    [data-testid="stMarkdownContainer"],
    [data-testid="stCaptionContainer"],
    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"],
    [data-testid="stWidgetLabel"] p,
    button[data-baseweb="tab"] p {{
        color: #ffffff !important;
    }}

    /* --- RIQUADRI CHIARI (st.success, st.warning, st.info, st.error): TESTO RIGOROSAMENTE NERO --- */
    [data-testid="stAlert"],
    [data-testid="stAlert"] p,
    [data-testid="stAlert"] span,
    [data-testid="stAlert"] div,
    [data-testid="stAlert"] strong,
    [data-testid="stAlert"] b,
    [data-testid="stAlert"] code,
    [data-testid="stAlertContainer"],
    [data-testid="stAlertContainer"] p,
    [data-testid="stAlertContainer"] span,
    [data-testid="stAlertContainer"] div,
    [data-testid="stAlertContainer"] strong,
    [data-testid="stAlertContainer"] code,
    [data-baseweb="notification"],
    [data-baseweb="notification"] p,
    [data-baseweb="notification"] span,
    [data-baseweb="notification"] div,
    [data-baseweb="notification"] strong,
    [data-baseweb="notification"] code,
    div.stAlert,
    div.stAlert p,
    div.stAlert span,
    div.stAlert div,
    div.stAlert strong,
    div.stAlert code {{
        color: #000000 !important;
    }}

    /* Sfondo del tag <code> dentro i riquadri chiari per renderlo ben leggibile in nero */
    [data-testid="stAlert"] code,
    [data-testid="stAlertContainer"] code,
    [data-baseweb="notification"] code,
    div.stAlert code {{
        background-color: rgba(0, 0, 0, 0.10) !important;
        color: #000000 !important;
        font-weight: 700 !important;
        padding: 2px 6px !important;
        border-radius: 5px !important;
    }}

    /* Eventuali menu a tendina aperti (popover) con sfondo chiaro: testo nero */
    [data-baseweb="popover"] li,
    [data-baseweb="popover"] li span,
    [data-baseweb="popover"] li div,
    [data-baseweb="menu"] li,
    [data-baseweb="menu"] li span,
    [data-baseweb="menu"] li div {{
        color: #0f172a !important;
    }}

    /* Barra laterale scura con testo bianco */
    [data-testid="stSidebar"] {{
        background-color: rgba(11, 15, 25, 0.90) !important;
        backdrop-filter: blur(8px);
        border-right: 1px solid rgba(148, 163, 184, 0.2);
    }}

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label {{
        color: #ffffff !important;
    }}

    /* Menu a tendina e campi di input scuri con testo bianco */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    div[data-baseweb="base-input"] {{
        background-color: rgba(15, 23, 42, 0.92) !important;
        color: #ffffff !important;
        border-color: rgba(148, 163, 184, 0.35) !important;
    }}

    /* Pulsanti scuri con bordo luminoso e scritta bianca */
    div.stButton > button {{
        background-color: rgba(30, 41, 59, 0.92) !important;
        color: #ffffff !important;
        border: 1px solid rgba(56, 189, 248, 0.5) !important;
        border-radius: 10px;
    }}
    div.stButton > button:hover {{
        background-color: rgba(14, 116, 144, 0.9) !important;
        border-color: #ffffff !important;
    }}

    [data-testid="stHeader"] {{
        background: transparent;
    }}

    /* Bordi arrotondati per tutti i grafici 3D e 2D */
    div[data-testid="stPlotlyChart"], iframe {{
        border-radius: 16px !important;
        overflow: hidden !important;
        border: 1px solid rgba(148, 163, 184, 0.25);
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.5);
        background-color: #05070a;
    }}

    /* Forza colore testo bianco anche dentro gli SVG dei grafici Plotly */
    div[data-testid="stPlotlyChart"] text {{
        fill: #ffffff !important;
    }}

    div[data-testid="stMetric"], div[data-testid="stDataFrame"], div[data-testid="stExpander"] {{
        background-color: rgba(15, 23, 42, 0.86) !important;
        backdrop-filter: blur(6px);
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.22);
        padding: 0.6rem;
    }}
</style>
""", unsafe_allow_html=True)

st.title("🧠 Brain Connectivity, Network Alignment & 3D Comparator (CONN)")
st.markdown(
    "Piattaforma per l'analisi topologica, **Network Alignment**, "
    "**Curvatura di Ricci**, **Robustezza al Rumore**, **3D MNI** e **Focus ROI Interattivo**."
)

# --- GENERAZIONE SAGOMA ANATOMICA 3D TRASPARENTE DEL CERVELLO (2 EMISFERI) ---
@st.cache_data
def build_brain_envelope_traces(coords):
    """Crea una sagoma 3D anatomica trasparente a due emisferi che avvolge le ROI MNI."""
    traces = []
    x_min, x_max = float(np.min(coords[:, 0])), float(np.max(coords[:, 0]))
    y_min, y_max = float(np.min(coords[:, 1])), float(np.max(coords[:, 1]))
    z_min, z_max = float(np.min(coords[:, 2])), float(np.max(coords[:, 2]))

    cx_all = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    cz = 0.5 * (z_min + z_max)

    rx = max((x_max - x_min) * 0.30, 28.0)
    ry = max((y_max - y_min) * 0.56, 65.0)
    rz = max((z_max - z_min) * 0.58, 48.0)

    u = np.linspace(0, 2 * np.pi, 36)
    v = np.linspace(0, np.pi, 24)
    uu, vv = np.meshgrid(u, v)

    for hemi_sign, name_h in [(-1, "Emisfero Sinistro"), (1, "Emisfero Destro")]:
        x_s = rx * np.cos(uu) * np.sin(vv)
        y_s = ry * np.sin(uu) * np.sin(vv)
        z_s = rz * np.cos(vv)

        if hemi_sign == -1:
            x_s = np.where(x_s > 0, x_s * 0.18, x_s)
        else:
            x_s = np.where(x_s < 0, x_s * 0.18, x_s)
        z_s = np.where(z_s < 0, z_s * 0.65, z_s)

        pts = np.column_stack([
            (cx_all + hemi_sign * (rx * 0.88) + x_s).ravel(),
            (cy + y_s).ravel(),
            (cz + z_s).ravel()
        ])
        hull = ConvexHull(pts)
        traces.append(go.Mesh3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
            i=hull.simplices[:, 0], j=hull.simplices[:, 1], k=hull.simplices[:, 2],
            color="#94a3b8",
            opacity=0.11,
            name=name_h,
            hoverinfo="skip",
            lighting=dict(ambient=0.75, diffuse=0.45, specular=0.2)
        ))
    return traces

# --- LETTURA METADATI E COVARIATE NUMERICHE DAL PROGETTO CONN ---
@st.cache_data
def load_conn_design(sbc_dir):
    proj_dir = os.path.abspath(os.path.join(sbc_dir, "..", "..", ".."))
    mat_candidates = sorted(
        [f for f in glob.glob(os.path.join(proj_dir, "*.mat")) if not os.path.basename(f).startswith("REX")],
        key=lambda x: (0 if os.path.basename(x).startswith("conn_") else 1, x)
    )
    for proj_file in mat_candidates:
        try:
            data = sio.loadmat(proj_file, struct_as_record=False, squeeze_me=True)
            if "CONN_x" not in data:
                continue
            conn_x = data["CONN_x"]
            raw_conds = np.atleast_1d(conn_x.Setup.conditions.names)
            conds = [str(c).strip() for c in raw_conds if str(c).strip()]

            raw_covs = np.atleast_1d(conn_x.Setup.l2covariates.names)
            covs = [str(c).strip() for c in raw_covs if str(c).strip()]
            vals = conn_x.Setup.l2covariates.values

            cov_vectors = {c: [] for c in covs}
            vals_list = list(np.atleast_1d(vals))

            if len(vals_list) == len(covs) and not isinstance(vals_list[0], (int, float, np.number)):
                for c_idx, c_name in enumerate(covs):
                    for v in np.atleast_1d(vals_list[c_idx]):
                        try:
                            fv = float(v)
                            cov_vectors[c_name].append(None if np.isnan(fv) else fv)
                        except (ValueError, TypeError):
                            cov_vectors[c_name].append(str(v).strip())
            else:
                for s_item in vals_list:
                    s_vec = np.atleast_1d(s_item)
                    for c_idx, c_name in enumerate(covs):
                        if c_idx < len(s_vec):
                            try:
                                fv = float(s_vec[c_idx])
                                cov_vectors[c_name].append(None if np.isnan(fv) else fv)
                            except (ValueError, TypeError):
                                cov_vectors[c_name].append(str(s_vec[c_idx]).strip())

            if any(len(v) > 0 for v in cov_vectors.values()):
                return os.path.basename(proj_file), conds, cov_vectors
        except Exception:
            continue
    return None, [], {}

# --- CARICAMENTO MATRICE CONN + COORDINATE MNI REALI ---
@st.cache_data
def load_conn_matrix_and_coords(filepath):
    mat = sio.loadmat(filepath)
    Z = np.array(mat["Z"], dtype=float)
    if Z.ndim == 3:
        Z = np.nanmean(Z, axis=2)
    n = min(Z.shape[0], Z.shape[1])
    Z = Z[:n, :n]
    Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(Z, 0.0)

    if "names" in mat:
        raw_names = mat["names"][0][:n]
        roi_names = [
            str(item[0]) if isinstance(item, np.ndarray) and item.size > 0 else f"ROI_{i+1}"
            for i, item in enumerate(raw_names)
        ]
    else:
        roi_names = [f"ROI_{i+1}" for i in range(n)]

    coords = None
    if "xyz" in mat:
        try:
            raw_xyz = mat["xyz"][0][:n]
            parsed = []
            for item in raw_xyz:
                arr = np.array(item, dtype=float).flatten()
                if arr.size >= 3 and not np.any(np.isnan(arr[:3])):
                    parsed.append(arr[:3])
                else:
                    parsed.append([0.0, 0.0, 0.0])
            coords = np.array(parsed, dtype=float)
        except Exception:
            coords = None

    if coords is None or np.all(coords == 0):
        rng = np.random.default_rng(42)
        phi = np.linspace(0, np.pi, n)
        theta = np.linspace(0, 4 * np.pi, n)
        x = 55 * np.sin(phi) * np.cos(theta) + rng.normal(0, 4, n)
        y = 70 * np.sin(phi) * np.sin(theta) + rng.normal(0, 4, n)
        z = 50 * np.cos(phi) + 10 + rng.normal(0, 4, n)
        coords = np.column_stack([x, y, z])

    return Z, roi_names, coords

# --- CLASSIFICAZIONE RETE ANATOMICA PER FILTRO ---
def infer_anatomical_network(roi_name):
    low = roi_name.lower()
    if any(k in low for k in ["defaultmode", "mpfc", "pcc", "precuneus", "angular", "ag ", "hippocampus", "parahippocampal"]):
        return "Default Mode / Memoria"
    if any(k in low for k in ["visual", "occipital", "fusiform", "tfus", "ofus", "lingual", "calcarine", "cuneal", "itg", "mt"]):
        return "Visual / Face Network"
    if any(k in low for k in ["sensorimotor", "precentral", "postcentral", "sma", "supplementary"]):
        return "Sensorimotor Network"
    if any(k in low for k in ["salience", "insular", "ic ", "acc", "cingulate", "supramarginal", "smg"]):
        return "Salience / Attentive"
    if any(k in low for k in ["frontoparietal", "frontal", "mfg", "sfg", "ifg", "fp "]):
        return "Executive / Frontoparietal"
    if any(k in low for k in ["amygdala", "thalamus", "caudate", "putamen", "pallidum", "accumbens", "limbic"]):
        return "Limbic / Subcortical"
    return "Altre Aree Corticali"

# --- CALCOLO CURVATURA DI FORMAN-RICCI ---
def compute_forman_ricci(G):
    edge_curv = {}
    node_curv = {u: 0.0 for u in G.nodes()}
    for u, v, d in G.edges(data=True):
        w_e = d.get("weight", 1.0)
        common_neighbors = list(nx.common_neighbors(G, u, v))
        triangles_weight = sum(
            (G[u][w].get("weight", 1.0) + G[v][w].get("weight", 1.0)) / 2.0
            for w in common_neighbors
        )
        f_ricci = (4.0 - G.degree(u) - G.degree(v)) * w_e + 3.0 * triangles_weight
        edge_curv[(u, v)] = f_ricci
        node_curv[u] += f_ricci
        node_curv[v] += f_ricci
    for u in node_curv:
        if G.degree(u) > 0:
            node_curv[u] /= G.degree(u)
    return edge_curv, node_curv

# --- COSTRUZIONE GRAFO E CALCOLO METRICHE ESSENZIALI ---
def analyze_brain_network(matrix, roi_names, threshold, sign_mode="Valore Assoluto |r|"):
    n = len(roi_names)
    G = nx.Graph()
    for i, name in enumerate(roi_names):
        G.add_node(i, label=name)

    for i in range(n):
        for j in range(i + 1, n):
            w = matrix[i, j]
            keep = False
            if sign_mode == "Valore Assoluto |r|" and abs(w) >= threshold:
                keep = True
            elif sign_mode == "Solo Correlazioni Positive (r >= soglia)" and w >= threshold:
                keep = True
            elif sign_mode == "Solo Anticorrelazioni Negative (r <= -soglia)" and w <= -threshold:
                keep = True
            if keep:
                G.add_edge(i, j, weight=abs(w), raw_weight=w, distance=1.0 / (abs(w) + 1e-6))

    deg_dict = dict(G.degree())
    str_dict = dict(G.degree(weight="weight"))
    clo_dict = nx.closeness_centrality(G, distance="distance") if G.number_of_edges() > 0 else {i: 0.0 for i in range(n)}
    bet_dict = nx.betweenness_centrality(G, weight="distance") if G.number_of_edges() > 0 else {i: 0.0 for i in range(n)}
    clu_dict = nx.clustering(G, weight="weight") if G.number_of_edges() > 0 else {i: 0.0 for i in range(n)}
    edge_ricci, node_ricci = compute_forman_ricci(G)

    avg_degree = float(np.mean(list(deg_dict.values()))) if deg_dict else 0.0
    avg_strength = float(np.mean(list(str_dict.values()))) if str_dict else 0.0
    clustering = float(np.mean(list(clu_dict.values()))) if clu_dict else 0.0
    global_eff = float(nx.global_efficiency(G)) if n > 1 else 0.0
    density = float(nx.density(G))
    avg_ricci = float(np.mean(list(edge_ricci.values()))) if edge_ricci else 0.0

    if G.number_of_edges() > 0:
        communities = nx.community.louvain_communities(G, weight="weight", seed=42)
        modularity = float(nx.community.modularity(G, communities, weight="weight"))
    else:
        communities = [{i} for i in range(n)]
        modularity = 0.0

    comm_labels = np.zeros(n, dtype=int)
    for comm_id, nodes in enumerate(communities):
        for node in nodes:
            comm_labels[node] = comm_id

    node_metrics = {
        "Degree (Grado)": np.array([deg_dict[i] for i in range(n)], dtype=float),
        "Weighted Degree (Strength)": np.array([str_dict[i] for i in range(n)], dtype=float),
        "Closeness Centrality": np.array([clo_dict[i] for i in range(n)], dtype=float),
        "Betweenness Centrality": np.array([bet_dict[i] for i in range(n)], dtype=float),
        "Clustering Coefficient": np.array([clu_dict[i] for i in range(n)], dtype=float),
        "Curvatura Forman-Ricci": np.array([node_ricci[i] for i in range(n)], dtype=float),
        "Comunità (Louvain)": comm_labels.astype(float),
    }

    summary_metrics = {
        "Archi attivi": G.number_of_edges(),
        "Densità": round(density, 3),
        "Grado Medio (Degree)": round(avg_degree, 2),
        "Weighted Degree Medio": round(avg_strength, 2),
        "Clustering Coefficient": round(clustering, 3),
        "Efficienza Globale": round(global_eff, 3),
        "Modularità (Louvain)": round(modularity, 3),
        "Curvatura Ricci Media": round(avg_ricci, 3),
    }
    return G, summary_metrics, node_metrics, comm_labels, edge_ricci

# --- RENDERING 3D NERO + SAGOMA CEREBRALE TRASPARENTE + FOCUS NODO ---
def build_3d_brain_figure(
    G, coords, roi_names, node_values, metric_label, title,
    show_shell=True, start_node=None, end_node=None, focus_node=None, colorscale="Plasma"
):
    traces = []

    if show_shell:
        traces.extend(build_brain_envelope_traces(coords))

    if focus_node is not None and 0 <= focus_node < len(roi_names):
        bg_x, bg_y, bg_z = [], [], []
        hi_x, hi_y, hi_z = [], [], []
        focus_neighbors = set(G.neighbors(focus_node))
        for u, v in G.edges():
            if u == focus_node or v == focus_node:
                hi_x.extend([coords[u, 0], coords[v, 0], None])
                hi_y.extend([coords[u, 1], coords[v, 1], None])
                hi_z.extend([coords[u, 2], coords[v, 2], None])
            else:
                bg_x.extend([coords[u, 0], coords[v, 0], None])
                bg_y.extend([coords[u, 1], coords[v, 1], None])
                bg_z.extend([coords[u, 2], coords[v, 2], None])

        traces.append(go.Scatter3d(
            x=bg_x, y=bg_y, z=bg_z,
            mode="lines",
            line=dict(color="rgba(226, 232, 240, 0.08)", width=1.2),
            hoverinfo="skip",
            name="Altre Connessioni"
        ))
        traces.append(go.Scatter3d(
            x=hi_x, y=hi_y, z=hi_z,
            mode="lines",
            line=dict(color="#facc15", width=6.5),
            hoverinfo="skip",
            name=f"Connessioni di {roi_names[focus_node]}"
        ))
    else:
        focus_neighbors = None
        edge_x, edge_y, edge_z = [], [], []
        for u, v in G.edges():
            edge_x.extend([coords[u, 0], coords[v, 0], None])
            edge_y.extend([coords[u, 1], coords[v, 1], None])
            edge_z.extend([coords[u, 2], coords[v, 2], None])

        traces.append(go.Scatter3d(
            x=edge_x, y=edge_y, z=edge_z,
            mode="lines",
            line=dict(color="rgba(56, 189, 248, 0.42)", width=2.2),
            hoverinfo="skip",
            name="Connessioni Funzionali"
        ))

    path_info = None
    if start_node is not None and end_node is not None and start_node != end_node:
        try:
            sp_nodes = nx.shortest_path(G, source=start_node, target=end_node, weight="distance")
            sp_x = [coords[idx, 0] for idx in sp_nodes]
            sp_y = [coords[idx, 1] for idx in sp_nodes]
            sp_z = [coords[idx, 2] for idx in sp_nodes]
            traces.append(go.Scatter3d(
                x=sp_x, y=sp_y, z=sp_z,
                mode="lines+markers",
                line=dict(color="#00ff88", width=7),
                marker=dict(size=9, color="#00ff88"),
                name="Shortest Path",
                hovertext=[f"Step {k+1}: {roi_names[idx]}" for k, idx in enumerate(sp_nodes)],
                hoverinfo="text"
            ))
            path_info = [roi_names[idx] for idx in sp_nodes]
        except nx.NetworkXNoPath:
            path_info = []

    hover_texts = [
        f"<b>{roi_names[i]}</b><br>"
        f"MNI: ({coords[i,0]:.1f}, {coords[i,1]:.1f}, {coords[i,2]:.1f})<br>"
        f"{metric_label}: {node_values[i]:.3f}<br>"
        f"Connessioni attive: {G.degree[i]}"
        for i in range(len(roi_names))
    ]

    v_min, v_max = float(np.min(node_values)), float(np.max(node_values))
    if v_max > v_min:
        sizes = 6.5 + 9.5 * (node_values - v_min) / (v_max - v_min)
    else:
        sizes = np.full(len(roi_names), 8.0)

    if focus_node is not None and 0 <= focus_node < len(roi_names):
        node_colors = []
        node_sizes = []
        for i in range(len(roi_names)):
            if i == focus_node:
                node_colors.append("rgba(239, 68, 68, 1.0)")
                node_sizes.append(16.0)
            elif focus_neighbors and i in focus_neighbors:
                node_colors.append("rgba(250, 204, 21, 0.98)")
                node_sizes.append(11.5)
            else:
                node_colors.append("rgba(71, 85, 105, 0.25)")
                node_sizes.append(5.0)

        traces.append(go.Scatter3d(
            x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
            mode="markers",
            text=hover_texts,
            hoverinfo="text",
            customdata=list(range(len(roi_names))),
            name="ROI Cerebrali",
            marker=dict(
                size=node_sizes,
                color=node_colors,
                opacity=0.95,
                line=dict(width=1, color="rgba(255, 255, 255, 0.5)")
            )
        ))
    else:
        traces.append(go.Scatter3d(
            x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
            mode="markers",
            text=hover_texts,
            hoverinfo="text",
            customdata=list(range(len(roi_names))),
            name="ROI Cerebrali",
            marker=dict(
                size=sizes,
                color=node_values,
                colorscale=colorscale,
                colorbar=dict(
                    title=dict(text=metric_label, font=dict(color="#ffffff")),
                    tickfont=dict(color="#ffffff"),
                    thickness=14,
                    len=0.7
                ),
                line=dict(width=1, color="#ffffff"),
                opacity=0.95
            )
        ))

    fig = go.Figure(data=traces)

    fig.update_layout(
        title=dict(text=title, x=0.02, font=dict(size=15, color="#ffffff")),
        showlegend=False,
        height=590,
        margin=dict(l=0, r=0, t=42, b=0),
        scene=dict(
            xaxis=dict(title=dict(text="X (Sx-Dx)", font=dict(color="#ffffff")), tickfont=dict(color="#ffffff"), backgroundcolor="#05070a", gridcolor="#334155", color="#ffffff"),
            yaxis=dict(title=dict(text="Y (Post-Ant)", font=dict(color="#ffffff")), tickfont=dict(color="#ffffff"), backgroundcolor="#05070a", gridcolor="#334155", color="#ffffff"),
            zaxis=dict(title=dict(text="Z (Inf-Sup)", font=dict(color="#ffffff")), tickfont=dict(color="#ffffff"), backgroundcolor="#05070a", gridcolor="#334155", color="#ffffff"),
            aspectmode="data",
            camera=dict(eye=dict(x=1.45, y=1.45, z=0.75))
        ),
        paper_bgcolor="#05070a",
        font=dict(color="#ffffff")
    )
    return fig, path_info

# --- RENDERING 3D NERO RETE DIFFERENZIALE / ALIGNMENT ---
def build_diff_alignment_3d(Ga, Gb, coords, roi_names, show_shell=True):
    traces = []
    if show_shell:
        traces.extend(build_brain_envelope_traces(coords))

    edges_a = {tuple(sorted(e)) for e in Ga.edges()}
    edges_b = {tuple(sorted(e)) for e in Gb.edges()}
    match_e = edges_a & edges_b
    only_a = edges_a - edges_b
    only_b = edges_b - edges_a

    gap_e = set()
    for u, v in list(only_a):
        if nx.has_path(Gb, u, v) and nx.shortest_path_length(Gb, u, v) == 2:
            gap_e.add((u, v))
    pure_only_a = only_a - gap_e

    def add_edge_trace(edge_set, color, name, width=2.5):
        ex, ey, ez = [], [], []
        for u, v in edge_set:
            ex.extend([coords[u, 0], coords[v, 0], None])
            ey.extend([coords[u, 1], coords[v, 1], None])
            ez.extend([coords[u, 2], coords[v, 2], None])
        traces.append(go.Scatter3d(
            x=ex, y=ey, z=ez, mode="lines",
            line=dict(color=color, width=width), name=name, hoverinfo="skip"
        ))

    add_edge_trace(match_e, "rgba(0, 230, 118, 0.48)", f"Match Conservati ({len(match_e)})", 2.5)
    add_edge_trace(pure_only_a, "rgba(255, 82, 82, 0.75)", f"Mismatch Solo Rete A ({len(pure_only_a)})", 3.5)
    add_edge_trace(only_b, "rgba(68, 138, 255, 0.75)", f"Mismatch Solo Rete B ({len(only_b)})", 3.5)
    add_edge_trace(gap_e, "rgba(255, 215, 64, 0.80)", f"Gap Indiretto Dist=2 ({len(gap_e)})", 3.0)

    traces.append(go.Scatter3d(
        x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
        mode="markers", text=roi_names, hoverinfo="text",
        marker=dict(size=6, color="#ffffff", line=dict(width=1, color="#0f172a")),
        name="ROI Cerebrali"
    ))

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=dict(
            text="Rete Differenziale 3D: Match (Verde), Mismatch A (Rosso), Mismatch B (Blu), Gap (Giallo)",
            x=0.02,
            font=dict(size=15, color="#ffffff")
        ),
        height=560,
        margin=dict(l=0, r=0, t=46, b=10),
        legend=dict(orientation="h", y=-0.05, font=dict(color="#ffffff", size=12), bgcolor="rgba(5, 7, 10, 0.8)"),
        scene=dict(
            xaxis=dict(title=dict(text="X", font=dict(color="#ffffff")), tickfont=dict(color="#ffffff"), backgroundcolor="#05070a", gridcolor="#334155", color="#ffffff"),
            yaxis=dict(title=dict(text="Y", font=dict(color="#ffffff")), tickfont=dict(color="#ffffff"), backgroundcolor="#05070a", gridcolor="#334155", color="#ffffff"),
            zaxis=dict(title=dict(text="Z", font=dict(color="#ffffff")), tickfont=dict(color="#ffffff"), backgroundcolor="#05070a", gridcolor="#334155", color="#ffffff"),
            aspectmode="data",
            camera=dict(eye=dict(x=1.45, y=1.45, z=0.75))
        ),
        paper_bgcolor="#05070a",
        font=dict(color="#ffffff")
    )
    return fig, len(match_e), len(pure_only_a), len(only_b), len(gap_e)

# ==============================================================================
# BARRA LATERALE: CONTROLLI UNIFICATI
# ==============================================================================
st.sidebar.header("1. Cartella Dati CONN")
default_path = APP_DIR
data_dir = st.sidebar.text_input("Percorso cartella SBC_01:", value=default_path)

mat_files = sorted(glob.glob(os.path.join(data_dir, "resultsROI_Subject*.mat")))
if not mat_files:
    st.warning("⚠️ Nessun file `resultsROI_Subject*.mat` trovato. Verifica il percorso della cartella `SBC_01` a sinistra.")
    st.stop()

file_map = {os.path.basename(f).replace("resultsROI_", "").replace(".mat", ""): f for f in mat_files}
file_keys = list(file_map.keys())
sample_mat, sample_rois, sample_coords = load_conn_matrix_and_coords(mat_files[0])
max_available_rois = sample_mat.shape[0]

st.sidebar.header("2. Modalità di Analisi")
mode = st.sidebar.radio(
    "Tipo di Confronto:",
    ["Confronto 4 Gruppi (DP vs Control × Familiar/Unfamiliar)", "Confronto 1 vs 1 (Singoli Soggetti)"]
)

st.sidebar.header("3. Parametri del Grafo & 3D")
num_rois = st.sidebar.slider("Numero di regioni (ROI):", min_value=10, max_value=max_available_rois, value=min(132, max_available_rois), step=2)
threshold = st.sidebar.slider("Soglia Peso Connessione |r|:", min_value=0.05, max_value=0.90, value=0.35, step=0.05)

sign_mode = st.sidebar.selectbox(
    "Gestione Segno Connessioni:",
    ["Valore Assoluto |r|", "Solo Correlazioni Positive (r >= soglia)", "Solo Anticorrelazioni Negative (r <= -soglia)"]
)

metric_choice = st.sidebar.selectbox(
    "Metrica di Centralità / Geometria (Colore Nodi 3D):",
    [
        "Closeness Centrality",
        "Weighted Degree (Strength)",
        "Degree (Grado)",
        "Betweenness Centrality",
        "Clustering Coefficient",
        "Curvatura Forman-Ricci",
        "Comunità (Louvain)"
    ]
)

net_filter = st.sidebar.selectbox(
    "Filtro Rete Anatomica:",
    [
        "Tutte le Reti",
        "Visual / Face Network",
        "Default Mode / Memoria",
        "Executive / Frontoparietal",
        "Salience / Attentive",
        "Sensorimotor Network",
        "Limbic / Subcortical"
    ]
)

show_shell = st.sidebar.checkbox("Mostra Sagoma Trasparente Cervello 3D", value=True)

# ==============================================================================
# LOGICA DI CARICAMENTO A SECONDA DELLA MODALITÀ
# ==============================================================================
if mode == "Confronto 4 Gruppi (DP vs Control × Familiar/Unfamiliar)":
    st.subheader("Analisi Sperimentale a 4 Gruppi: Prosopagnosia (DP) vs Controlli (Control)")
    proj_name, cond_list, cov_vectors = load_conn_design(data_dir)

    default_dp_fam, default_ctrl_fam, default_dp_unfam, default_ctrl_unfam = [], [], [], []

    if proj_name and cond_list and cov_vectors:
        st.success(f"✅ Metadati caricati dal progetto **{proj_name}**")
        cov_names = list(cov_vectors.keys())

        grp_cov = next((c for c in cov_names if c.lower() == "group"), cov_names[0])
        fam_cov = next((c for c in cov_names if "fam" in c.lower()), cov_names[min(1, len(cov_names)-1)])

        c_d1, c_d2, c_d3, c_d4, c_d5 = st.columns(5)
        with c_d1:
            sel_grp_var = st.selectbox("Variabile Gruppo:", cov_names, index=cov_names.index(grp_cov))
            grp_vals = cov_vectors[sel_grp_var]
            unique_grp = sorted(list({v for v in grp_vals if v is not None}), key=lambda x: str(x))
        with c_d2:
            val_dp = st.selectbox(
                "Codice Gruppo DP:", unique_grp, index=0,
                format_func=lambda v: f"{v} ({sum(1 for x in grp_vals if x == v)} sogg.)"
            )
        with c_d3:
            val_ctrl = st.selectbox(
                "Codice Gruppo Control:", unique_grp, index=min(1, len(unique_grp)-1),
                format_func=lambda v: f"{v} ({sum(1 for x in grp_vals if x == v)} sogg.)"
            )
        fam_vals = cov_vectors[fam_cov]
        unique_fam = sorted(list({v for v in fam_vals if v is not None}), key=lambda x: str(x))
        with c_d4:
            val_fam = st.selectbox(
                f"Codice Familiar ({fam_cov}):", unique_fam, index=min(1, len(unique_fam)-1),
                format_func=lambda v: f"{v} ({sum(1 for x in fam_vals if x == v)} sogg.)"
            )
        with c_d5:
            val_unfam = st.selectbox(
                f"Codice Unfamiliar ({fam_cov}):", unique_fam, index=0,
                format_func=lambda v: f"{v} ({sum(1 for x in fam_vals if x == v)} sogg.)"
            )

        sex_cov = next((c for c in cov_names if any(k in c.lower() for k in ["sex", "gender", "sesso"])), None)
        age_cov = next((c for c in cov_names if any(k in c.lower() for k in ["age", "eta", "età"])), None)
        valid_subj_mask = [True] * len(grp_vals)

        if sex_cov or age_cov:
            with st.expander("🧬 Filtri Demografici Stratificati (Sesso / Età)", expanded=False):
                f_c1, f_c2 = st.columns(2)
                if sex_cov:
                    s_vals = cov_vectors[sex_cov]
                    u_sex = sorted(list({v for v in s_vals if v is not None}), key=lambda x: str(x))
                    sel_sex = f_c1.multiselect(f"Filtra per {sex_cov}:", u_sex, default=u_sex)
                    for idx_s in range(len(valid_subj_mask)):
                        if idx_s < len(s_vals) and s_vals[idx_s] not in sel_sex:
                            valid_subj_mask[idx_s] = False
                if age_cov:
                    a_vals = [v for v in cov_vectors[age_cov] if isinstance(v, (int, float))]
                    if a_vals:
                        min_a, max_a = float(min(a_vals)), float(max(a_vals))
                        if max_a > min_a:
                            age_rng = f_c2.slider(f"Fascia {age_cov}:", min_a, max_a, (min_a, max_a))
                            for idx_s, av in enumerate(cov_vectors[age_cov]):
                                if isinstance(av, (int, float)) and not (age_rng[0] <= av <= age_rng[1]):
                                    valid_subj_mask[idx_s] = False

        has_two_conds = any(k.endswith("_Condition002") for k in file_keys)
        cond_fam_tag = "Condition001"
        cond_unfam_tag = "Condition002" if has_two_conds else "Condition001"

        n_subj = min(len(grp_vals), len(fam_vals))
        for s_idx in range(n_subj):
            if not valid_subj_mask[s_idx]:
                continue
            g_v, f_v = grp_vals[s_idx], fam_vals[s_idx]
            s_num = s_idx + 1
            if has_two_conds:
                if g_v == val_dp:
                    if f"Subject{s_num:03d}_{cond_fam_tag}" in file_map:
                        default_dp_fam.append(f"Subject{s_num:03d}_{cond_fam_tag}")
                    if f"Subject{s_num:03d}_{cond_unfam_tag}" in file_map:
                        default_dp_unfam.append(f"Subject{s_num:03d}_{cond_unfam_tag}")
                elif g_v == val_ctrl:
                    if f"Subject{s_num:03d}_{cond_fam_tag}" in file_map:
                        default_ctrl_fam.append(f"Subject{s_num:03d}_{cond_fam_tag}")
                    if f"Subject{s_num:03d}_{cond_unfam_tag}" in file_map:
                        default_ctrl_unfam.append(f"Subject{s_num:03d}_{cond_unfam_tag}")
            else:
                key_s = f"Subject{s_num:03d}_Condition001"
                if key_s in file_map:
                    if g_v == val_dp and f_v == val_fam:
                        default_dp_fam.append(key_s)
                    elif g_v == val_ctrl and f_v == val_fam:
                        default_ctrl_fam.append(key_s)
                    elif g_v == val_dp and f_v == val_unfam:
                        default_dp_unfam.append(key_s)
                    elif g_v == val_ctrl and f_v == val_unfam:
                        default_ctrl_unfam.append(key_s)

    with st.expander("📂 Verifica / Modifica i file assegnati ai 4 gruppi", expanded=not bool(default_dp_fam)):
        c_g1, c_g2, c_g3, c_g4 = st.columns(4)
        with c_g1:
            files_dp_fam = st.multiselect(f"1. DP Familiar ({len(default_dp_fam)})", file_keys, default=default_dp_fam)
        with c_g2:
            files_ctrl_fam = st.multiselect(f"2. Control Familiar ({len(default_ctrl_fam)})", file_keys, default=default_ctrl_fam)
        with c_g3:
            files_dp_unfam = st.multiselect(f"3. DP Unfamiliar ({len(default_dp_unfam)})", file_keys, default=default_dp_unfam)
        with c_g4:
            files_ctrl_unfam = st.multiselect(f"4. Control Unfamiliar ({len(default_ctrl_unfam)})", file_keys, default=default_ctrl_unfam)

    if not (files_dp_fam and files_ctrl_fam and files_dp_unfam and files_ctrl_unfam):
        st.warning("⚠️ Uno dei 4 gruppi risulta vuoto: seleziona manualmente i soggetti nei 4 riquadri qui sopra oppure controlla i codici nei menu.")
        st.stop()

    def get_group_stack(selected_keys, max_r):
        mats = []
        rois_ref, coords_ref = None, None
        for k in selected_keys:
            m, r, c = load_conn_matrix_and_coords(file_map[k])
            if rois_ref is None:
                rois_ref, coords_ref = r, c
            mats.append(m)
        min_n = min([max_r] + [m.shape[0] for m in mats])
        stacked = np.stack([m[:min_n, :min_n] for m in mats], axis=0)
        return stacked, np.mean(stacked, axis=0), rois_ref[:min_n], coords_ref[:min_n]

    stack_dp_fam, mat_dp_fam, rois_all, coords_all = get_group_stack(files_dp_fam, num_rois)
    stack_ctrl_fam, mat_ctrl_fam, _, _ = get_group_stack(files_ctrl_fam, num_rois)
    stack_dp_unfam, mat_dp_unfam, _, _ = get_group_stack(files_dp_unfam, num_rois)
    stack_ctrl_unfam, mat_ctrl_unfam, _, _ = get_group_stack(files_ctrl_unfam, num_rois)

    limit = min(mat_dp_fam.shape[0], mat_ctrl_fam.shape[0], mat_dp_unfam.shape[0], mat_ctrl_unfam.shape[0])
    matrices_dict = {
        "Control Familiar": mat_ctrl_fam[:limit, :limit],
        "DP Familiar": mat_dp_fam[:limit, :limit],
        "Control Unfamiliar": mat_ctrl_unfam[:limit, :limit],
        "DP Unfamiliar": mat_dp_unfam[:limit, :limit],
    }
    stacks_dict = {
        "Control Familiar": stack_ctrl_fam[:, :limit, :limit],
        "DP Familiar": stack_dp_fam[:, :limit, :limit],
        "Control Unfamiliar": stack_ctrl_unfam[:, :limit, :limit],
        "DP Unfamiliar": stack_dp_unfam[:, :limit, :limit],
    }
    rois_all = rois_all[:limit]
    coords_all = coords_all[:limit]

else:
    st.sidebar.header("4. Selezione Singoli Cervelli")
    subj_a = st.sidebar.selectbox("Cervello A:", file_keys, index=0)
    subj_b = st.sidebar.selectbox("Cervello B:", file_keys, index=min(1, len(file_keys) - 1))

    mat_a, rois_a, coords_a = load_conn_matrix_and_coords(file_map[subj_a])
    mat_b, rois_b, _ = load_conn_matrix_and_coords(file_map[subj_b])
    limit = min(num_rois, len(rois_a), len(rois_b))
    matrices_dict = {
        subj_a: mat_a[:limit, :limit],
        subj_b: mat_b[:limit, :limit],
    }
    stacks_dict = {
        subj_a: mat_a[:limit, :limit][np.newaxis, :, :],
        subj_b: mat_b[:limit, :limit][np.newaxis, :, :],
    }
    rois_all = rois_a[:limit]
    coords_all = coords_a[:limit]

# --- APPLICAZIONE FILTRO RETE ANATOMICA ---
if net_filter == "Tutte le Reti":
    keep_idx = list(range(len(rois_all)))
else:
    keep_idx = [i for i, r in enumerate(rois_all) if infer_anatomical_network(r) == net_filter]
    if len(keep_idx) < 3:
        st.warning(f"⚠️ Meno di 3 ROI trovate per '{net_filter}' con {num_rois} ROI. Aumenta lo slider 'Numero di regioni (ROI)' a 132.")
        keep_idx = list(range(len(rois_all)))

rois = [rois_all[i] for i in keep_idx]
coords = coords_all[keep_idx]
filtered_mats = {name: m[np.ix_(keep_idx, keep_idx)] for name, m in matrices_dict.items()}
filtered_stacks = {name: st_arr[:, keep_idx, :][:, :, keep_idx] for name, st_arr in stacks_dict.items()}

analyzed = {}
for name, m in filtered_mats.items():
    G, s_met, n_met, c_lab, e_ricci = analyze_brain_network(m, rois, threshold, sign_mode=sign_mode)
    analyzed[name] = {
        "mat": m, "stack": filtered_stacks[name], "G": G,
        "summary": s_met, "node_metrics": n_met, "comm": c_lab, "edge_ricci": e_ricci
    }

# --- SHORTEST PATH ANALYSIS NELLA BARRA LATERALE ---
st.sidebar.header("4. Shortest Path Analysis (3D)")
use_sp = st.sidebar.checkbox("Evidenzia Cammino Minimo (Shortest Path)", value=False)
start_idx, end_idx = None, None
if use_sp:
    start_idx = st.sidebar.selectbox("Nodo Sorgente (Start):", range(len(rois)), format_func=lambda i: rois[i], index=0)
    end_idx = st.sidebar.selectbox("Nodo Destinazione (End):", range(len(rois)), format_func=lambda i: rois[i], index=min(5, len(rois)-1))

# ==============================================================================
# SCHEDE PRINCIPALI (6 SCHEDE)
# ==============================================================================
tab_3d, tab_mat, tab_met, tab_align, tab_rob, tab_focus = st.tabs([
    "🧠 1. Cervello 3D",
    "🟦 2. Matrici & Correlazione",
    "📊 3. Metriche & Ricci",
    "🔗 4. Network Alignment",
    "🛡️ 5. Robustezza al Rumore",
    "🔍 6. Focus ROI"
])

group_names = list(analyzed.keys())

# ------------------------------------------------------------------------------
# TAB 1: CERVELLO 3D INTERATTIVO
# ------------------------------------------------------------------------------
with tab_3d:
    view_3d_mode = st.radio(
        "Modalità Vista 3D:",
        ["Confronto 3D Affiancato (Side-by-Side)", "3D Interattiva Singola"],
        horizontal=True
    )

    if view_3d_mode == "3D Interattiva Singola":
        sel_single = st.selectbox("Seleziona Cervello / Gruppo da esplorare in 3D:", group_names, index=0)
        item = analyzed[sel_single]
        fig_single, sp_path = build_3d_brain_figure(
            item["G"], coords, rois, item["node_metrics"][metric_choice], metric_choice,
            f"Rete Cerebrale Interattiva 3D: {sel_single} ({metric_choice})",
            show_shell=show_shell, start_node=start_idx, end_node=end_idx
        )
        st.plotly_chart(fig_single, use_container_width=True, theme=None)
        if use_sp:
            if sp_path:
                st.success(f"🛤️ **Cammino Minimo ({len(sp_path)-1} passaggi):** " + " ➡️ ".join(sp_path))
            else:
                st.warning("⚠️ Nessun percorso continuo tra i due nodi con la soglia attuale.")
    else:
        col_sel1, col_sel2 = st.columns(2)
        with col_sel1:
            g_left = st.selectbox("Cervello 3D Sinistro:", group_names, index=0)
        with col_sel2:
            g_right = st.selectbox("Cervello 3D Destro:", group_names, index=min(1, len(group_names)-1))

        c3d_1, c3d_2 = st.columns(2)
        with c3d_1:
            it_l = analyzed[g_left]
            fig_l, sp_l = build_3d_brain_figure(
                it_l["G"], coords, rois, it_l["node_metrics"][metric_choice], metric_choice,
                f"{g_left} ({metric_choice})",
                show_shell=show_shell, start_node=start_idx, end_node=end_idx
            )
            st.plotly_chart(fig_l, use_container_width=True, theme=None)
            if use_sp and sp_l:
                st.caption("🛤️ Path Sinistro: " + " ➡️ ".join(sp_l))

        with c3d_2:
            it_r = analyzed[g_right]
            fig_r, sp_r = build_3d_brain_figure(
                it_r["G"], coords, rois, it_r["node_metrics"][metric_choice], metric_choice,
                f"{g_right} ({metric_choice})",
                show_shell=show_shell, start_node=start_idx, end_node=end_idx
            )
            st.plotly_chart(fig_r, use_container_width=True, theme=None)
            if use_sp and sp_r:
                st.caption("🛤️ Path Destro: " + " ➡️ ".join(sp_r))

# ------------------------------------------------------------------------------
# TAB 2: MATRICI DI CONNETTIVITÀ & CORRELAZIONE PARAMETRICA VS NON PARAMETRICA
# ------------------------------------------------------------------------------
with tab_mat:
    c_m1, c_m2, c_m3 = st.columns([2, 2, 2])
    with c_m1:
        m_a_name = st.selectbox("Matrice A:", group_names, index=0, key="mat_a_sel")
    with c_m2:
        m_b_name = st.selectbox("Matrice B:", group_names, index=min(1, len(group_names)-1), key="mat_b_sel")
    with c_m3:
        corr_method = st.selectbox("Metodo Correlazione Globale:", ["Pearson (Parametrico)", "Spearman (Non Parametrico)"])

    mat_A = analyzed[m_a_name]["mat"]
    mat_B = analyzed[m_b_name]["mat"]
    mat_D = mat_A - mat_B

    if "Pearson" in corr_method:
        r_val = float(np.corrcoef(mat_A.flatten(), mat_B.flatten())[0, 1])
    else:
        r_val = float(stats.spearmanr(mat_A.flatten(), mat_B.flatten()).statistic)

    ari_val = float(adjusted_rand_score(analyzed[m_a_name]["comm"], analyzed[m_b_name]["comm"]))
    mae_val = float(np.mean(np.abs(mat_D)))

    k1, k2, k3 = st.columns(3)
    k1.metric(f"Similarità Globale ({corr_method.split()[0]})", f"{r_val:.3f}")
    k2.metric("Somiglianza Moduli Louvain (ARI)", f"{ari_val:.3f}")
    k3.metric("Differenza Assoluta Media |A - B|", f"{mae_val:.3f}")

    def style_dark_hm(fig, title_text):
        fig.update_xaxes(showticklabels=False, title_text="", linecolor="#ffffff")
        fig.update_yaxes(showticklabels=False, title_text="", linecolor="#ffffff")
        fig.update_coloraxes(
            colorbar=dict(
                tickfont=dict(color="#ffffff"),
                title=dict(font=dict(color="#ffffff"))
            )
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#05070a",
            plot_bgcolor="#05070a",
            font=dict(color="#ffffff"),
            title=dict(text=title_text, x=0.02, font=dict(size=15, color="#ffffff")),
            margin=dict(l=15, r=15, t=48, b=15)
        )
        return fig

    hm1, hm2, hm3 = st.columns(3)
    with hm1:
        st.plotly_chart(style_dark_hm(px.imshow(mat_A, x=rois, y=rois, color_continuous_scale="RdBu_r", zmin=-1, zmax=1), m_a_name), use_container_width=True, theme=None)
    with hm2:
        st.plotly_chart(style_dark_hm(px.imshow(mat_B, x=rois, y=rois, color_continuous_scale="RdBu_r", zmin=-1, zmax=1), m_b_name), use_container_width=True, theme=None)
    with hm3:
        st.plotly_chart(style_dark_hm(px.imshow(mat_D, x=rois, y=rois, color_continuous_scale="PuOr_r", zmin=-0.5, zmax=0.5), f"Differenza ({m_a_name} - {m_b_name})"), use_container_width=True, theme=None)

    if len(group_names) == 4:
        st.markdown("---")
        st.markdown("#### Matrice di Interazione 2×2: `(Control Fam - Control Unfam) - (DP Fam - DP Unfam)`")
        inter_m = (analyzed["Control Familiar"]["mat"] - analyzed["Control Unfamiliar"]["mat"]) - (analyzed["DP Familiar"]["mat"] - analyzed["DP Unfamiliar"]["mat"])
        st.plotly_chart(style_dark_hm(px.imshow(inter_m, x=rois, y=rois, color_continuous_scale="PuOr_r", zmin=-0.5, zmax=0.5), "Effetto Specifico della Familiarità (Control vs DP)"), use_container_width=True, theme=None)

# ------------------------------------------------------------------------------
# TAB 3: METRICHE TOPOLOGICHE & CURVATURA DI RICCI
# ------------------------------------------------------------------------------
with tab_met:
    st.subheader("Tabella Comparativa delle Metriche Topologiche Essenziali")
    summary_table = {"Metrica Topologica": list(analyzed[group_names[0]]["summary"].keys())}
    for g_name in group_names:
        summary_table[g_name] = [str(v) for v in analyzed[g_name]["summary"].values()]
    st.dataframe(pd.DataFrame(summary_table), use_container_width=True, hide_index=True)

    st.subheader(f"Top 15 Regioni Cerebrali per {metric_choice}")
    bar_rows = []
    top_indices = np.argsort(analyzed[group_names[0]]["node_metrics"][metric_choice])[::-1][:15]
    for idx in top_indices:
        for g_name in group_names:
            bar_rows.append({
                "Regione (ROI)": rois[idx],
                "Gruppo / Cervello": g_name,
                metric_choice: round(float(analyzed[g_name]["node_metrics"][metric_choice][idx]), 4)
            })
    fig_bar = px.bar(pd.DataFrame(bar_rows), x="Regione (ROI)", y=metric_choice, color="Gruppo / Cervello", barmode="group", template="plotly_dark")
    fig_bar.update_xaxes(
        title=dict(text="Regione (ROI)", font=dict(color="#ffffff", size=13)),
        tickfont=dict(color="#ffffff", size=11),
        linecolor="#ffffff",
        showline=True
    )
    fig_bar.update_yaxes(
        title=dict(text=metric_choice, font=dict(color="#ffffff", size=13)),
        tickfont=dict(color="#ffffff", size=11),
        linecolor="#ffffff",
        showline=True,
        gridcolor="rgba(255, 255, 255, 0.15)"
    )
    fig_bar.update_layout(
        paper_bgcolor="#05070a",
        plot_bgcolor="#05070a",
        font=dict(color="#ffffff"),
        legend=dict(
            title=dict(text="Gruppo / Cervello", font=dict(color="#ffffff", size=12)),
            font=dict(color="#ffffff", size=12),
            bgcolor="rgba(5, 7, 10, 0.8)"
        )
    )
    st.plotly_chart(fig_bar, use_container_width=True, theme=None)

    st.markdown("---")
    st.subheader("Top 5 Archi Ponte Critici (Curvatura di Forman-Ricci)")
    st.caption("Gli archi con curvatura più negativa agiscono da 'ponti' fondamentali tra moduli cerebrali distinti.")
    ricci_grp = st.selectbox("Seleziona Rete:", group_names, key="ricci_sel")
    e_ricci_dict = analyzed[ricci_grp]["edge_ricci"]
    if e_ricci_dict:
        bridge_rows = [
            {
                "Regione 1": rois[u],
                "Regione 2": rois[v],
                "Curvatura Forman-Ricci": round(val, 3)
            }
            for (u, v), val in sorted(e_ricci_dict.items(), key=lambda x: x[1])[:5]
        ]
        st.dataframe(pd.DataFrame(bridge_rows), use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# TAB 4: NETWORK ALIGNMENT (CONFRONTO STRUTTURALE & 3D DIFFERENZIALE)
# ------------------------------------------------------------------------------
with tab_align:
    st.subheader("Network Alignment: Confronto Strutturale & Rete Differenziale 3D")
    al_c1, al_c2 = st.columns(2)
    with al_c1:
        al_a = st.selectbox("Rete Sorgente A:", group_names, index=0, key="al_a")
    with al_c2:
        al_b = st.selectbox("Rete Target B:", group_names, index=min(1, len(group_names)-1), key="al_b")

    Ga, Gb = analyzed[al_a]["G"], analyzed[al_b]["G"]

    edges_a = {tuple(sorted(e)) for e in Ga.edges()}
    edges_b = {tuple(sorted(e)) for e in Gb.edges()}
    conserved = len(edges_a & edges_b)
    denom_s3 = len(edges_a) + len(edges_b) - conserved
    s3_score = (conserved / denom_s3) if denom_s3 > 0 else 0.0

    fig_diff3d, n_match, n_mis_a, n_mis_b, n_gap = build_diff_alignment_3d(Ga, Gb, coords, rois, show_shell)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("S3 (Conservazione Archi)", f"{s3_score:.3f}")
    m2.metric("Match Conservati", f"{n_match}")
    m3.metric("Mismatch (Solo A / Solo B)", f"{n_mis_a} / {n_mis_b}")
    m4.metric("Gap (Percorsi Dist=2)", f"{n_gap}")

    st.plotly_chart(fig_diff3d, use_container_width=True, theme=None)

# ------------------------------------------------------------------------------
# TAB 5: ANALISI DI ROBUSTEZZA AL RUMORE
# ------------------------------------------------------------------------------
with tab_rob:
    st.subheader("Analisi di Robustezza al Rumore (Rimozione Casuale Archi 5% – 25%)")
    st.markdown(
        "Verifica quanto restano stabili l'allineamento strutturale ($S^3$) e le comunità cerebrali (**ARI**) "
        "quando si rimuove casualmente il **5%, 10%, 15%, 20% e 25%** delle connessioni."
    )

    rob_c1, rob_c2 = st.columns(2)
    with rob_c1:
        rob_grp = st.selectbox("Rete di Riferimento da perturbare:", group_names, index=0, key="rob_grp")
    with rob_c2:
        n_runs = st.slider("Numero di ripetizioni Monte Carlo per livello di rumore:", min_value=5, max_value=30, value=15, step=5)

    if st.button("🧪 Avvia Test di Robustezza (5% → 25%)"):
        G_orig = analyzed[rob_grp]["G"]
        comm_orig = analyzed[rob_grp]["comm"]
        orig_edges = list(G_orig.edges(data=True))

        if len(orig_edges) < 10:
            st.warning("⚠️ Troppi pochi archi attivi per eseguire il test di rumore. Abbassa la soglia |r| nella barra a sinistra.")
        else:
            noise_levels = [0.05, 0.10, 0.15, 0.20, 0.25]
            rob_rows = []
            rng = np.random.default_rng(42)
            edges_orig_set = {tuple(sorted((u, v))) for u, v, _ in orig_edges}

            prog = st.progress(0)
            for step_i, nl in enumerate(noise_levels):
                s3_runs, ari_runs = [], []
                n_remove = max(1, int(len(orig_edges) * nl))
                for _ in range(n_runs):
                    keep_indices = rng.choice(len(orig_edges), size=len(orig_edges) - n_remove, replace=False)
                    G_pert = nx.Graph()
                    G_pert.add_nodes_from(G_orig.nodes())
                    for ki in keep_indices:
                        u, v, d = orig_edges[ki]
                        G_pert.add_edge(u, v, **d)

                    edges_pert_set = {tuple(sorted(e)) for e in G_pert.edges()}
                    cons = len(edges_orig_set & edges_pert_set)
                    denom = len(edges_orig_set) + len(edges_pert_set) - cons
                    s3_runs.append(cons / denom if denom > 0 else 0.0)

                    if G_pert.number_of_edges() > 0:
                        c_pert = nx.community.louvain_communities(G_pert, weight="weight", seed=42)
                        lab_pert = np.zeros(len(rois), dtype=int)
                        for cid, nodes in enumerate(c_pert):
                            for nd in nodes:
                                lab_pert[nd] = cid
                        ari_runs.append(adjusted_rand_score(comm_orig, lab_pert))
                    else:
                        ari_runs.append(0.0)

                rob_rows.append({
                    "Livello Rumore (%)": f"{int(nl*100)}%",
                    "Conservazione Archi S3 (Media)": round(float(np.mean(s3_runs)), 3),
                    "Deviazione Std S3": round(float(np.std(s3_runs)), 3),
                    "Stabilità Comunità ARI (Media)": round(float(np.mean(ari_runs)), 3),
                    "Deviazione Std ARI": round(float(np.std(ari_runs)), 3),
                })
                prog.progress((step_i + 1) / len(noise_levels))

            df_rob = pd.DataFrame(rob_rows)
            st.dataframe(df_rob, use_container_width=True, hide_index=True)

            fig_rob = go.Figure()
            fig_rob.add_trace(go.Scatter(
                x=df_rob["Livello Rumore (%)"], y=df_rob["Conservazione Archi S3 (Media)"],
                mode="lines+markers", name="S3 (Conservazione Archi)", line=dict(width=3, color="#00e676")
            ))
            fig_rob.add_trace(go.Scatter(
                x=df_rob["Livello Rumore (%)"], y=df_rob["Stabilità Comunità ARI (Media)"],
                mode="lines+markers", name="ARI (Stabilità Moduli Louvain)", line=dict(width=3, color="#448aff")
            ))
            fig_rob.update_layout(
                template="plotly_dark",
                paper_bgcolor="#05070a",
                plot_bgcolor="#05070a",
                font=dict(color="#ffffff"),
                title=dict(
                    text=f"Curva di Robustezza al Rumore — {rob_grp} ({n_runs} iterazioni per livello)",
                    x=0.02,
                    font=dict(size=15, color="#ffffff")
                ),
                legend=dict(
                    font=dict(color="#ffffff", size=12),
                    bgcolor="rgba(5, 7, 10, 0.8)"
                ),
                yaxis=dict(
                    range=[0, 1.05],
                    title=dict(text="Punteggio di Stabilità (0 - 1)", font=dict(color="#ffffff", size=13)),
                    tickfont=dict(color="#ffffff", size=12),
                    linecolor="#ffffff",
                    showline=True,
                    gridcolor="rgba(255, 255, 255, 0.18)"
                ),
                xaxis=dict(
                    title=dict(text="Percentuale di Connessioni Rimosse", font=dict(color="#ffffff", size=13)),
                    tickfont=dict(color="#ffffff", size=12),
                    linecolor="#ffffff",
                    showline=True,
                    gridcolor="rgba(255, 255, 255, 0.18)"
                )
            )
            st.plotly_chart(fig_rob, use_container_width=True, theme=None)

# ------------------------------------------------------------------------------
# TAB 6: FOCUS ROI INTERATTIVO (CLIC SUL NODO 3D + SELETTORE RAPIDO)
# ------------------------------------------------------------------------------
with tab_focus:
    st.subheader("🔍 Focus ROI Interattivo")
    st.caption(
        "Clicca su un nodo direttamente nel cervello 3D (oppure scegli la regione dal menu rapido): "
        "tutte le altre connessioni diventeranno quasi trasparenti e si illumineranno in oro solo quelle del nodo selezionato."
    )

    if "clicked_roi_idx" not in st.session_state or (
        st.session_state["clicked_roi_idx"] is not None and st.session_state["clicked_roi_idx"] >= len(rois)
    ):
        st.session_state["clicked_roi_idx"] = None

    fc_top1, fc_top2, fc_top3 = st.columns([2, 2.5, 1])
    with fc_top1:
        focus_grp = st.selectbox("Rete / Gruppo:", group_names, index=0, key="focus_grp_main")
    with fc_top2:
        roi_options = [None] + list(range(len(rois)))
        curr_val = st.session_state["clicked_roi_idx"] if st.session_state["clicked_roi_idx"] in roi_options else None
        chosen_roi = st.selectbox(
            "Regione (ROI) in evidenza:",
            roi_options,
            index=roi_options.index(curr_val),
            format_func=lambda i: "— Tutte le connessioni (nessun nodo isolato) —" if i is None else rois[i],
            key="focus_roi_dropdown"
        )
        if chosen_roi != st.session_state["clicked_roi_idx"]:
            st.session_state["clicked_roi_idx"] = chosen_roi
            st.rerun()
    with fc_top3:
        st.write("")
        if st.button("🔄 Reset Rete", key="reset_focus_btn"):
            st.session_state["clicked_roi_idx"] = None
            st.rerun()

    active_focus = st.session_state["clicked_roi_idx"]
    item_focus = analyzed[focus_grp]

    title_focus = (
        f"Focus su: {rois[active_focus]} ({item_focus['G'].degree[active_focus]} connessioni dirette)"
        if active_focus is not None else
        f"Rete Completa 3D: {focus_grp} — Clicca su un nodo"
    )

    fig_focus_3d, _ = build_3d_brain_figure(
        item_focus["G"], coords, rois, item_focus["node_metrics"][metric_choice], metric_choice,
        title_focus,
        show_shell=show_shell, focus_node=active_focus
    )
    fig_focus_3d.update_layout(clickmode="event+select")

    if PLOTLY_EVENTS_AVAILABLE:
        clicked_pts = plotly_events(
            fig_focus_3d,
            click_event=True,
            hover_event=False,
            select_event=False,
            override_height=590,
            key="focus_3d_events"
        )
        if clicked_pts:
            pt = clicked_pts[0]
            if pt.get("curveNumber") == len(fig_focus_3d.data) - 1:
                new_idx = int(pt["pointNumber"])
                if 0 <= new_idx < len(rois) and new_idx != st.session_state["clicked_roi_idx"]:
                    st.session_state["clicked_roi_idx"] = new_idx
                    st.rerun()
    else:
        event_data = st.plotly_chart(
            fig_focus_3d,
            use_container_width=True,
            theme=None,
            on_select="rerun",
            selection_mode=["points"],
            key="focus_brain_chart"
        )
        if event_data and isinstance(event_data, dict):
            pts = event_data.get("selection", {}).get("points", [])
            if pts:
                pt = pts[0]
                new_idx = None
                if pt.get("customdata") is not None:
                    cd = pt["customdata"]
                    new_idx = int(cd[0]) if isinstance(cd, list) else int(cd)
                elif pt.get("point_number") is not None:
                    cand = int(pt["point_number"])
                    if 0 <= cand < len(rois):
                        new_idx = cand
                if new_idx is not None and new_idx != st.session_state["clicked_roi_idx"]:
                    st.session_state["clicked_roi_idx"] = new_idx
                    st.rerun()

    if active_focus is not None:
        G_f = item_focus["G"]
        mat_f = item_focus["mat"]
        nbs = sorted(list(G_f.neighbors(active_focus)), key=lambda nb: abs(mat_f[active_focus, nb]), reverse=True)
        st.success(f"🎯 **Nodo selezionato:** `{rois[active_focus]}` — Connessioni attive sopra soglia: **{len(nbs)}**")
        if nbs:
            df_nb = pd.DataFrame([
                {
                    "Regione Collegata": rois[nb],
                    "Correlazione (r)": round(float(mat_f[active_focus, nb]), 3),
                    "Forza |r|": round(abs(float(mat_f[active_focus, nb])), 3)
                }
                for nb in nbs
            ])
            st.dataframe(df_nb, use_container_width=True, hide_index=True)