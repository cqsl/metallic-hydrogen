import os
import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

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
    plt.rcParams["xtick.labelsize"] = fontsizes["footnotesize"]
    plt.rcParams["ytick.labelsize"] = fontsizes["footnotesize"]
    plt.rcParams["font.size"] = fontsizes["small"]
    plt.rcParams["legend.fontsize"] = fontsizes["footnotesize"]
    rcParams["text.usetex"] = True
    plt.rcParams["font.family"] = "serif"
    return {
        "fontsizes": fontsizes,
        "colors": {"quantumviolet": _quantumviolet, "quantumgray": _quantumgray},
    }


def plot_setup_1_inset(aspect_ratio=1 / 1.62, width_ratio=1.0, wide=False):
    """One (main) plot with one inset."""
    width = (_wide_width if wide else _width) * width_ratio
    height = width * aspect_ratio

    height *= 1.2  # fine-tune figsize height
    fig, ax = plt.subplots(figsize=(width, height), dpi=300, facecolor="white")

    ## Add inset
    left, bottom = 0.18, 0.5
    inset_width, inset_height = 0.4, 0.4
    ax_inset = fig.add_axes([left, bottom, inset_width, inset_height], projection="3d")

    return fig, ax, ax_inset


global_setup(columns="twocolumn", paper="a4paper", fontsize=10)

linestyles = ["--", "-.", ":", "-"]


## Load MC configurations (in BCC crystal)
folderpath = os.getcwd() + "/data/"

samples_filename = "mc_samples_hydrogen_N=16_d=3_rs=1.31_alpha=1.00_rc=10.64_nmax=10_n-bf=2-mpnn-ee-ep-pp-YiI_jastrow=Yij-yukawa-ee-pade-ep-pseudopots_slater=yi-bloch-like-orbitals-s_gaussians-orbs_init=bcc_iter=7000.npy"
N = int(re.search(r"N=(\d+)", samples_filename).group(1))
d = int(re.search("d=(\d+)", samples_filename).group(1))
rs = float(re.search(r"rs=([0-9\.]+)", samples_filename).group(1))
L = (4 * np.pi / 3 * N) ** (1 / d) * rs  # [a0]

mc_samples = np.load(
    os.path.join(folderpath, samples_filename)
)  # (number_of_ranks, n_chains_per_rank, n_samples_per_chain, hilbert.size)
samples = mc_samples.reshape(-1, 2 * N, d)  # (M,2*N*d)
num_samples = 300  # number of samples to plot


## Load and unpack pair correlation data
filename = "radial_distribution_function_hydrogen_N=54_d=3_rs=1.31_alpha=1.00_rc=15.96_nmax=10_n-bf=2-mpnn-ee-ep-pp-YiI_jastrow=Yij-yukawa-ee-pade-ep-pseudopots_slater=yi-bloch-like-orbitals-s_gaussians-orbs_init=bcc"

data = np.load(folderpath + filename + ".npz")
r_axis = data["r_axis"]
rdf_ee_mixed = data["rdf_ee_mixed"]
rdf_up_up = data["rdf_up_up"]
rdf_ep = data["rdf_ep"]
rdf_pp = data["rdf_pp"]


## Plot pair correlation functions
fig, ax, ax_inset = plot_setup_1_inset()
ax.plot(r_axis, rdf_ee_mixed, linestyle=linestyles[0], label="$g_\mathrm{ee}(r)$")
# ax.plot(r_axis, rdf_up_up, label=r'$g_{\mathrm{e}\!_\uparrow \! \mathrm{e}\!_\uparrow} \! (r)$')  # reduce spacing with "\!"
ax.plot(
    r_axis,
    rdf_up_up,
    linestyle=linestyles[1],
    label=r"$g_{\mathrm{e}_\uparrow \mathrm{e}_\uparrow} (r)$",
)
ax.plot(r_axis, rdf_ep, linestyle=linestyles[2], label="$g_\mathrm{ep}(r)$")
ax.plot(r_axis, rdf_pp, linestyle=linestyles[3], label="$g_\mathrm{pp}(r)$")
ax.set_xlabel("$r/a_0$")
ax.legend()

## Plot BCC configuration inset
markersize = 3  # taking a large markersize for the inset make nice (smooth/averaged) clouds of points
alpha_electron = 0.03
alpha_proton = 0.05
for x in samples[:num_samples]:
    x = x.reshape(-1, d)
    ri = x[:N, :]
    RI = x[N:, :]
    ax_inset.scatter(*ri.T, color="tab:blue", alpha=alpha_electron, s=markersize)
    ax_inset.scatter(*RI.T, color="tab:red", alpha=alpha_proton, s=markersize)
## Add more ticks and remove the numerical values labelling the axes (to create a grid and give perspective to the 3D inset)
num_grid_lines = 5
ax_inset.set_xticks(np.linspace(0, L, num_grid_lines))
ax_inset.set_yticks(np.linspace(0, L, num_grid_lines))
ax_inset.set_zticks(np.linspace(0, L, num_grid_lines))
ax_inset.set_xticklabels([])
ax_inset.set_yticklabels([])
ax_inset.set_zticklabels([])
ax_inset.set_xlim(0, L)
ax_inset.set_ylim(0, L)
ax_inset.set_zlim(0, L)


plt.tight_layout()
outfilename = "pair_correlation_function_N=54_with_bcc_configurations_N=16.pdf"
# plt.savefig(outfilename, dpi=300, bbox_inches='tight')
plt.show()
