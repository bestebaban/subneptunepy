import streamlit as st
import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go

st.set_page_config(page_title="🪐 Sub-Neptune Visualizer", layout="wide")
st.title("🪐 Sub-Neptune Atmosphere Visualizer")

# ── file path ─────────────────────────────────────────────────────────────────
filename = "/Users/arielli/Downloads/sub_neptune_tidallock.out1.00401.nc"

# ── sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.header("Controls")

VARNAMES = ["press","rho","vel1","vel2","vel3","H2O","H2O_l_","H2O_l_p_"]
varname  = st.sidebar.selectbox("Variable", VARNAMES)
shape    = st.sidebar.radio("Shape", ["Sphere","Cube"], horizontal=True)
cmap     = st.sidebar.selectbox("Colormap", ["jet","viridis","plasma","RdBu","hot","turbo","greys"])
level    = st.sidebar.slider("Vertical level", 0, 99, 0, help="0=deep, 99=top of atmosphere")
opacity  = st.sidebar.slider("Opacity", 0.1, 1.0, 1.0, 0.05)

st.sidebar.markdown("---")
st.sidebar.subheader("Color Scale")
pct_lo = st.sidebar.slider("Min percentile", 0.0,  49.0,  2.0, 0.5)
pct_hi = st.sidebar.slider("Max percentile", 51.0, 100.0, 98.0, 0.5)

st.sidebar.markdown("---")
st.sidebar.subheader("Overlays")
show_labels = st.sidebar.toggle("Face labels", value=True)
show_axis   = st.sidebar.toggle("N/S axis",    value=True)
show_grid   = st.sidebar.toggle("Show grid",   value=False)

st.sidebar.markdown("---")
st.sidebar.subheader("Camera")
CAMERA_PRESETS = {
    "Default":     dict(eye=dict(x=1.8,  y=1.5,  z=1.6),  up=dict(x=0,y=1,z=0)),
    "Front":       dict(eye=dict(x=0,    y=0,    z=2.5),  up=dict(x=0,y=1,z=0)),
    "Back":        dict(eye=dict(x=0,    y=0,    z=-2.5), up=dict(x=0,y=1,z=0)),
    "Left":        dict(eye=dict(x=-2.5, y=0,    z=0),    up=dict(x=0,y=1,z=0)),
    "Right":       dict(eye=dict(x=2.5,  y=0,    z=0),    up=dict(x=0,y=1,z=0)),
    "North (Top)": dict(eye=dict(x=0,    y=2.5,  z=0),    up=dict(x=0,y=0,z=-1)),
    "South (Bot)": dict(eye=dict(x=0,    y=-2.5, z=0),    up=dict(x=0,y=0,z=1)),
    "Isometric":   dict(eye=dict(x=1.8,  y=1.8,  z=1.8),  up=dict(x=0,y=1,z=0)),
}
view_name = st.sidebar.selectbox("View preset", list(CAMERA_PRESETS.keys()))
zoom      = st.sidebar.slider("Zoom", 0.3, 3.0, 1.0, 0.1)
col1, col2, col3 = st.sidebar.columns(3)
eye_x = col1.number_input("Eye X", value=CAMERA_PRESETS[view_name]["eye"]["x"], step=0.1)
eye_y = col2.number_input("Eye Y", value=CAMERA_PRESETS[view_name]["eye"]["y"], step=0.1)
eye_z = col3.number_input("Eye Z", value=CAMERA_PRESETS[view_name]["eye"]["z"], step=0.1)

# ── load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_variable(varname, level):
    with nc.Dataset(filename) as ds:
        var = ds.variables[varname]
        if varname in ('H2O_l_', 'H2O_l_p_') and var.ndim == 4:
            data = np.sum(var[0, :, :, :], axis=0)
        elif var.ndim == 4:
            data = np.asarray(var[0, level, :, :])
        elif var.ndim == 3:
            data = np.asarray(var[level, :, :])
        else:
            data = np.asarray(var[:, :])
    data = np.asarray(data)
    data = np.flipud(data)   # INV_VERTICAL
    return data

data = load_variable(varname, level)
ny, nx = data.shape
N = ny // 2

# ── extract panels ────────────────────────────────────────────────────────────
panels_raw = {
    "north": data[0:N,   0:N    ],
    "back":  data[0:N,   N:2*N  ],
    "south": data[0:N,   2*N:3*N],
    "left":  data[N:2*N, 0:N    ],
    "front": data[N:2*N, N:2*N  ],
    "right": data[N:2*N, 2*N:3*N],
}

FACE_ORIENTATION = {
    "north": dict(rot=-1, flipud=False, fliplr=False),
    "front": dict(rot=0,  flipud=False, fliplr=False),
    "left":  dict(rot=0,  flipud=False, fliplr=False),
    "right": dict(rot=0,  flipud=False, fliplr=False),
    "south": dict(rot=1,  flipud=False, fliplr=False),
    "back":  dict(rot=0,  flipud=False, fliplr=False),
}

def orient_face(face, rot=0, flipud=False, fliplr=False):
    out = face.copy()
    if rot != 0: out = np.rot90(out, k=rot)
    if flipud:   out = np.flipud(out)
    if fliplr:   out = np.fliplr(out)
    return out

panels = {name: orient_face(p, **FACE_ORIENTATION[name])
          for name, p in panels_raw.items()}

# ── color scale ───────────────────────────────────────────────────────────────
vals = data[np.isfinite(data)]
vmin, vmax = np.percentile(vals, [pct_lo, pct_hi])

def mpl_cmap_to_plotly(name, n=256):
    c = plt.get_cmap(name)
    return [[i/(n-1), f"rgb({int(255*r)},{int(255*g)},{int(255*b)})"]
            for i,(r,g,b,_) in enumerate(c(np.linspace(0,1,n)))]

plotly_colorscale = mpl_cmap_to_plotly(cmap)

# ── face geometry ─────────────────────────────────────────────────────────────
u     = np.linspace(-1, 1, N)
v_img = np.linspace( 1,-1, N)
H, W  = np.meshgrid(u, v_img)
ones  = np.ones_like(H)

def cube_to_sphere(X, Y, Z):
    L = np.sqrt(X**2 + Y**2 + Z**2)
    return X/L, Y/L, Z/L

def make_face(X, Y, Z, panel, name):
    Xp, Yp, Zp = cube_to_sphere(X, Y, Z) if shape=="Sphere" else (X, Y, Z)
    return go.Surface(
        x=Xp, y=Yp, z=Zp,
        surfacecolor=panel,
        colorscale=plotly_colorscale,
        cmin=vmin, cmax=vmax,
        showscale=False, opacity=opacity, name=name,
        lighting=dict(ambient=1.0, diffuse=0.0, specular=0.0, roughness=1.0),
        hovertemplate=f"{name}<br>value: %{{surfacecolor:.3e}}<extra></extra>",
    )

# ── build traces ──────────────────────────────────────────────────────────────
traces = [
    make_face( H,     W,     ones,  panels["front"], "Front"),
    make_face( ones,  W,    -H,     panels["right"], "Right"),
    make_face(-H,     W,    -ones,  panels["back"],  "Back" ),
    make_face(-ones,  W,     H,     panels["left"],  "Left" ),
    make_face( H,     ones, -W,     panels["north"], "North"),
    make_face( H,    -ones,  W,     panels["south"], "South"),
]

# colorbar
traces.append(go.Surface(
    x=[[0,0],[0,0]], y=[[0,0],[0,0]], z=[[0,0],[0,0]],
    surfacecolor=[[vmin,vmax],[vmin,vmax]],
    colorscale=plotly_colorscale, cmin=vmin, cmax=vmax,
    showscale=True, opacity=0, hoverinfo="skip",
    colorbar=dict(title=dict(text=varname, font=dict(color="white",size=13)),
                  thickness=18, len=0.6, tickfont=dict(color="white"), x=1.0)
))

# cube edges
if shape == "Cube":
    corners = np.array([[-1,-1,-1],[-1,-1,1],[-1,1,-1],[-1,1,1],
                        [1,-1,-1],[1,-1,1],[1,1,-1],[1,1,1]])
    for i,j in [(0,1),(0,2),(0,4),(3,1),(3,2),(3,7),
                (5,1),(5,4),(5,7),(6,2),(6,4),(6,7)]:
        p0,p1 = corners[i], corners[j]
        traces.append(go.Scatter3d(
            x=[p0[0],p1[0]], y=[p0[1],p1[1]], z=[p0[2],p1[2]],
            mode="lines", line=dict(color="white",width=2),
            hoverinfo="skip", showlegend=False))

# N/S axis
if show_axis:
    traces.append(go.Scatter3d(x=[0,0], y=[-1.4,1.4], z=[0,0],
        mode="lines", line=dict(color="white",width=5),
        hoverinfo="skip", showlegend=False))
    traces.append(go.Scatter3d(x=[0,0], y=[-1.6,1.6], z=[0,0],
        mode="markers+text", marker=dict(size=5,color="white"),
        text=["S","N"], textposition=["bottom center","top center"],
        textfont=dict(color="white",size=18,family="Arial Black"),
        hoverinfo="skip", showlegend=False))

# face labels
if show_labels:
    traces.append(go.Scatter3d(
        x=[0,0,-1.2,1.2,0,0], y=[0,0,0,0,1.2,-1.2], z=[1.2,-1.2,0,0,0,0],
        mode="text", text=["Front","Back","Left","Right","North","South"],
        textfont=dict(color="white",size=12,family="Arial"),
        hoverinfo="skip", showlegend=False))

# ── layout ────────────────────────────────────────────────────────────────────
camera = dict(
    eye=dict(x=eye_x/zoom, y=eye_y/zoom, z=eye_z/zoom),
    up=CAMERA_PRESETS[view_name]["up"]
)

fig = go.Figure(data=traces)
fig.update_layout(
    title=dict(text=f"Sub-Neptune {varname} — {shape} | Level {level}",
               font=dict(color="white",size=15), x=0.5, xanchor="center"),
    scene=dict(
        xaxis=dict(visible=show_grid, range=[-1,1], autorange=False, showgrid=show_grid, zeroline=False),
        yaxis=dict(visible=show_grid, range=[-1,1], autorange=False, showgrid=show_grid, zeroline=False),
        zaxis=dict(visible=show_grid, range=[-1,1], autorange=False, showgrid=show_grid, zeroline=False),
        aspectmode="cube", bgcolor="black", camera=camera,
    ),
    paper_bgcolor="black", font_color="white",
    margin=dict(l=0, r=0, t=60, b=0),
    legend=dict(visible=False),
)

# ── stats ─────────────────────────────────────────────────────────────────────
c1,c2,c3,c4 = st.columns(4)
c1.metric("Min",  f"{vals.min():.3e}")
c2.metric("Max",  f"{vals.max():.3e}")
c3.metric("Mean", f"{vals.mean():.3e}")
c4.metric("Std",  f"{vals.std():.3e}")

st.plotly_chart(fig, use_container_width=True)
