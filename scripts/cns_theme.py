import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy.stats import gaussian_kde

# Consistent Nature/Cell semantic palette across ALL figures
SUBTYPE_ORDER = ['EBV', 'MSI', 'CIN', 'GS']
SUBTYPE_COLORS = {
    'EBV': '#0B775E',  # Deep Teal-Green
    'MSI': '#D55E00',  # Okabe-Ito Vermilion
    'CIN': '#7570B3',  # Muted Slate Purple
    'GS':  '#8C9E5E',  # Olive Sage
}
SUBTYPE_LS = {
    'EBV': '-',
    'MSI': ':',
    'CIN': '--',
    'GS':  '-.',
}

ECOTYPE_ORDER = ['EC1', 'EC2', 'EC3', 'EC4']
ECOTYPE_COLORS = {
    'EC1': '#4E79A7',  # Cool Steel Blue (Immune-desert)
    'EC2': '#B07AA1',  # Dusty Mauve (Stromal/Epi)
    'EC3': '#F28E2B',  # Warm Amber (Intermediate)
    'EC4': '#0B775E',  # Deep Teal (Inflamed-T/IFNG)
}

LINEAGE_COLORS = {
    'CD8+ T': '#D55E00',
    'CD4+ T': '#E69F00',
    'Innate lymphoid': '#CC79A7',
    'B': '#0072B2',
    'Plasma': '#56B4E9',
    'Myeloid': '#009E73',
    'Mast': '#7570B3',
    'Epithelial': '#8C6D31',
    'Fibroblast': '#999999',
    'Endothelial': '#1B9E77',
    'Mural': '#66A61E',
    'Glial': '#B2ABD2',
}

def apply_cns_style():
    mpl.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
        'font.size': 7.8,
        'font.weight': 'bold',
        'axes.titlesize': 8.4,
        'axes.titleweight': 'bold',
        'axes.labelsize': 8.0,
        'axes.labelweight': 'bold',
        'xtick.labelsize': 7.0,
        'ytick.labelsize': 7.0,
        'legend.fontsize': 6.6,
        'axes.linewidth': 0.85,
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'xtick.major.size': 2.6,
        'ytick.major.size': 2.6,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
        'savefig.facecolor': 'white',
        'figure.facecolor': 'white',
        'axes.grid': False,
    })

def add_panel_tag(ax, label, x=-0.14, y=1.06, fontsize=10.5):
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=fontsize, fontweight='bold', va='bottom', ha='left', color='#111111')

def draw_raincloud(ax, data_list, positions, colors, width=0.33, show_mean=True, point_size=5.5, alpha_pt=0.42, jitter_w=0.068, box_w=0.10):
    """CNS-grade raincloud: smooth half-violin (right) + slim IQR box w/ median bar + jittered points (left) + crisp offset mean diamond."""
    rng = np.random.default_rng(42)
    for vals, pos, col in zip(data_list, positions, colors):
        v = np.asarray(vals, dtype=float)
        v = v[np.isfinite(v)]
        if len(v) < 3:
            continue
        # Smooth half violin on the right
        kde = gaussian_kde(v, bw_method='scott')
        pad = (v.max() - v.min()) * 0.04 if v.max() > v.min() else 0.1
        ys = np.linspace(v.min() - pad, v.max() + pad, 140)
        ds = kde(ys)
        ds = ds / (ds.max() + 1e-12) * width
        verts = [(pos + box_w/2 + 0.03, ys[0])] + list(zip(pos + box_w/2 + 0.03 + ds, ys)) + [(pos + box_w/2 + 0.03, ys[-1])]
        ax.add_patch(Polygon(verts, facecolor=col, edgecolor=col, alpha=0.34, lw=0.65, zorder=2))
        # Slim boxplot at center
        q25, q50, q75 = np.percentile(v, [25, 50, 75])
        iqr = q75 - q25
        lo = v[v >= q25 - 1.5*iqr].min()
        hi = v[v <= q75 + 1.5*iqr].max()
        ax.plot([pos, pos], [lo, hi], color='#2B2B2B', lw=0.75, zorder=3)
        ax.add_patch(plt.Rectangle((pos - box_w/2, q25), box_w, max(q75 - q25, 1e-6),
                                   facecolor=col, edgecolor='#2B2B2B', lw=0.65, alpha=0.88, zorder=4))
        ax.plot([pos - box_w/2, pos + box_w/2], [q50, q50], color='white', lw=1.35, zorder=5)
        # Jittered data points on the left (clear gap from box)
        jx = pos - box_w/2 - 0.10 + rng.uniform(-jitter_w, jitter_w, size=len(v))
        ax.scatter(jx, v, s=point_size, color=col, alpha=alpha_pt, edgecolors='none', zorder=2)
        # Mean marker plotted as clean tiny black-outlined diamond slightly to the right edge of box so it never hides the white median line
        if show_mean:
            ax.scatter([pos + box_w/2 + 0.03], [v.mean()], s=14, marker='D', facecolor='white', edgecolor='#111111', lw=0.75, zorder=6)

def add_sig_bracket(ax, x1, x2, y, h, label, fontsize=6.6, color='#222222', lw=0.65):
    """Clean horizontal significance bracket with centred asterisk label."""
    if not label:
        return
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=color, lw=lw, clip_on=False)
    ax.text((x1 + x2) / 2.0, y + h * 1.12, label, ha='center', va='bottom',
            fontsize=fontsize, fontweight='bold', color=color, clip_on=False)

def fmt_p(p):
    if p is None or not np.isfinite(p):
        return 'p = NA'
    if p < 1e-10:
        return f'p = {p:.1e}'
    if p < 0.001:
        return f'p = {p:.2e}'
    return f'p = {p:.3f}'

def p_star(p):
    if p is None or not np.isfinite(p): return ''
    if p < 0.001: return '***'
    if p < 0.005: return '**'
    if p < 0.05: return '*'
    return ''

def subtle_grid(ax, axis='y'):
    ax.grid(axis=axis, color='#E9ECEF', lw=0.5, ls='-', zorder=0)
    ax.set_axisbelow(True)

def save_fig(fig, base_path, dpi=450):
    fig.savefig(base_path + '.pdf', bbox_inches='tight', pad_inches=0.07)
    fig.savefig(base_path + '.png', dpi=dpi, bbox_inches='tight', pad_inches=0.07)
    plt.close(fig)
    print(f'Saved: {base_path}.png & .pdf')
