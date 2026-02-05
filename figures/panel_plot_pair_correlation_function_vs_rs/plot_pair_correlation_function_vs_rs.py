import os
import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.colors import PowerNorm

########################### PLOT SETTINGS ###########################
## The following is taken from: https://github.com/quantum-journal/quantum-journal/tree/v5.0
_widths = {
    "onecolumn": {
        "a4paper": 5.93,  # a4paper columnwidth = 426.79135 pt = 5.93 in
        "letterpaper": 6.16,  # letterpaper columnwidth = 443.57848 pt = 6.16 in
    },
    "twocolumn": {
        "a4paper": 3.22,  # a4paper columnwidth = 231.84843 pt = 3.22 in
        "letterpaper": 3.34,  # letterpaper columnwidth = 240.24199 pt = 3.34 in
    },
}
_wide_widths = {
    "onecolumn": {
        "a4paper": 5.93,  # a4paper wide columnwidth = 426.79135 pt = 5.93 in
        "letterpaper": 6.16,  # letterpaper wide columnwidth = 443.57848 pt = 6.16 in
    },
    "twocolumn": {
        "a4paper": 6.72,  # a4paper wide linewidth = 483.69687 pt = 6.72 in
        "letterpaper": 6.95,  # letterpaper wide linewidth = 500.48400 pt = 6.95 in
    },
}
_fontsizes = {
    10: {
        "tiny": 5,
        "scriptsize": 7,
        "footnotesize": 8,
        "small": 9,
        "normalsize": 10,
        "large": 12,
        "Large": 14,
        "LARGE": 17,
        "huge": 20,
        "Huge": 25,
    },
    11: {
        "tiny": 6,
        "scriptsize": 8,
        "footnotesize": 9,
        "small": 10,
        "normalsize": 11,
        "large": 12,
        "Large": 14,
        "LARGE": 17,
        "huge": 20,
        "Huge": 25,
    },
    12: {
        "tiny": 6,
        "scriptsize": 8,
        "footnotesize": 10,
        "small": 11,
        "normalsize": 12,
        "large": 14,
        "Large": 17,
        "LARGE": 20,
        "huge": 25,
        "Huge": 25,
    },
}
_width = 1
_wide_width = 1
_quantumviolet = "#53257F"
_quantumgray = "#555555"


def global_setup(columns="twocolumn", paper="a4paper", fontsize=10):
    plt.rcdefaults()
    plt.style.use(["seaborn-v0_8-white", "quantum-plots.mplstyle"])
    global _width
    _width = _widths[columns][paper]
    global _wide_width
    _wide_width = _wide_widths[columns][paper]
    ## Use the default fontsize scaling of LaTeX
    global _fontsizes
    fontsizes = _fontsizes[fontsize]
    plt.rcParams["axes.labelsize"] = fontsizes["normalsize"]
    plt.rcParams["axes.titlesize"] = fontsizes["normalsize"]
    plt.rcParams["xtick.labelsize"] = fontsizes["LARGE"]  ## modified !!
    plt.rcParams["ytick.labelsize"] = fontsizes["LARGE"]  ## modified !!
    plt.rcParams["font.size"] = fontsizes["small"]
    plt.rcParams["legend.fontsize"] = fontsizes["footnotesize"]
    rcParams["text.usetex"] = True
    plt.rcParams["font.family"] = "serif"
    return {
        "fontsizes": fontsizes,
        "colors": {"quantumviolet": _quantumviolet, "quantumgray": _quantumgray},
    }


global_setup(columns="twocolumn", paper="a4paper", fontsize=10)


folderpath = os.getcwd() + "/data/"
filenames = [
    "pair_correlation_function_hydrogen_N=8_d=3_rs=1.20_alpha=1.00_rc=7.74_nmax=10_n-bf=1-mpnn-ee-ep-pp-YiI_jastrow=Yij-yukawa-ee-pade-ep-pseudopots_slater=yi-bloch-like-orbitals-s_twowfs=static-p-and-pp-wf",
    "pair_correlation_function_hydrogen_N=8_d=3_rs=1.00_alpha=1.00_rc=6.45_nmax=10_n-bf=1-mpnn-ee-ep-pp-YiI_jastrow=Yij-yukawa-ee-pade-ep-pseudopots_slater=yi-bloch-like-orbitals-s_twowfs=static-p-and-pp-wf",
    "pair_correlation_function_hydrogen_N=8_d=3_rs=0.80_alpha=1.00_rc=5.16_nmax=10_n-bf=1-mpnn-ee-ep-pp-YiI_jastrow=Yij-yukawa-ee-pade-ep-pseudopots_slater=yi-bloch-like-orbitals-s_twowfs=static-p-and-pp-wf",
    "pair_correlation_function_hydrogen_N=8_d=3_rs=0.60_alpha=1.00_rc=3.87_nmax=10_n-bf=1-mpnn-ee-ep-pp-YiI_jastrow=Yij-yukawa-ee-pade-ep-pseudopots_slater=yi-bloch-like-orbitals-s_twowfs=static-p-and-pp-wf",
    "pair_correlation_function_hydrogen_N=8_d=3_rs=0.40_alpha=1.00_rc=2.58_nmax=10_n-bf=1-mpnn-ee-ep-pp-YiI_jastrow=Yij-yukawa-ee-pade-ep-pseudopots_slater=yi-bloch-like-orbitals-s_twowfs=static-p-and-pp-wf",
    "pair_correlation_function_hydrogen_N=8_d=3_rs=0.20_alpha=1.00_rc=1.29_nmax=10_n-bf=1-mpnn-ee-ep-pp-YiI_jastrow=Yij-yukawa-ee-pade-ep-pseudopots_slater=yi-bloch-like-orbitals-s_twowfs=static-p-and-pp-wf",
]

fig, axes = plt.subplots(1, 6, figsize=(12, 8), subplot_kw={"projection": "3d"})

global_max = float("-inf")  # global max for the color scale
for filename in filenames:
    data = np.load(folderpath + filename + ".npz")
    estimators = data["estimators"]
    N = int(re.search("N=(\d+)", filename).group(1))
    L = data["L"]
    n = N / L**3
    estimators /= (N - 1) * n  # Normalize estimators
    global_max = max(global_max, estimators.max())

# Set up color normalization
norm = PowerNorm(
    gamma=0.5, vmin=0.8, vmax=global_max
)  # gamma < 1 enhances smaller values

for i, filename in enumerate(filenames):
    ax = axes[i % 6]  # Get the correct subplot

    N = int(re.search("N=(\d+)", filename).group(1))
    rs = float(re.search("rs=([\d\.]+)", filename).group(1))

    ## Load and unpack data
    data = np.load(folderpath + filename + ".npz")
    num_coords = data["num_coords"]
    L = data["L"]
    # coords = data['rs']
    coords = data["grid_points"]
    estimators = data["estimators"]

    ## For one reference particle at \mathbf{r}_i, the probability of finding another particle at \mathbf{r}_i + \mathbf{r} in a small volume (dV)
    ## is (N-1)/V, since there are N-1 other particles in volume (V). Over N reference particles, the expected number of pairs with displacement
    ## \mathbf{r} in dV is: N(N-1)/V dV = n(N-1) dV, n=N/V. (In the helium code I was dividing by V*n^2, because V*n^2=N^2/V, and I implicitly
    ## made the approximation that N(N-1)=N^2)
    n = N / L**3
    estimators /= (N - 1) * n
    assert num_coords[0] == num_coords[1]
    print(f"rs={rs}, max(g(r))={np.max(estimators)}")

    x = coords[:, 0]
    y = coords[:, 1]
    z = coords[:, 2]

    ## Only plot estimators above a certain threshold
    threshold = 0.8
    mask = estimators > threshold
    x = x[mask]
    y = y[mask]
    z = z[mask]
    estimators = estimators[mask]

    sc = ax.scatter(x, y, z, c=estimators, cmap="viridis", norm=norm, rasterized=True)

    # Remove ticks and axis values
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])
    ax.set_title(f"$r_s= \ ${rs}", y=1.02, fontsize=18)

plt.tight_layout()
plt.subplots_adjust(wspace=0.18, hspace=-0.25)
outfilename = "pair_corerlation_function_panel_plot_N=8.pdf"
# plt.savefig(outfilename, dpi=200, bbox_inches='tight')
plt.show()
