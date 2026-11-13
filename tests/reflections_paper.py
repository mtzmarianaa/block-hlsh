import numpy as np
import matplotlib.pyplot as plt
from numpy.linalg import norm
import matplotlib as mpl
import sys
from math import sqrt, ceil
from pathlib import Path
from src.block_hlsh.lsh_blocks import givens_refrot_apply

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.block_hlsh.utils import darjeeling

# Plot by color: teals from darjeeling
c_D = darjeeling()
teals = c_D[2] # Teals
violets = c_D[6] # Violets
rose = c_D[4]
sepia = c_D[3]
mustard = c_D[1]
colA = c_D[0][2] # Rust for the original vector x0
pathPlots = "/Users/mmartine/Library/Mobile Documents/com~apple~CloudDocs/Documents/"
pathPlots += "Documents-MarianasMacBookPro/EPFL/Block HRHT/Figures/KacsWalk/"

nDisc = int(16*np.pi)
nSamples = 10000
nSamples_1 = ceil( sqrt(nSamples) )
nSamples_2 = ceil( (nSamples)**(1/3) )
nSamples_3 = ceil( (nSamples)**(1/4) )
sphereZoom = 1.6 # Zoom of the 3D sphere inside its axes (the axes box itself is unchanged)

def getSphere():
    '''
    Parametrization of the sphere to be plotted in 3D
    '''
    u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:20j]
    x = np.cos(u)*np.sin(v)
    y = np.sin(u)*np.sin(v)
    z = np.cos(v)
    return x, y, z

def plotPlotSphere(ax):
    '''
    Plot the sphere in 3D
    '''
    x, y, z = getSphere()
    ax.plot_wireframe(x, y, z, color=c_D[3][0], alpha=0.4, linewidths = 0.35)
    ax.set_box_aspect([1,1,1], zoom = sphereZoom)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])

def plotx0(ax, x0):
    '''
    Plot the original vector x0 in 3D
    '''
    ax.quiver(0, 0, 0, x0[0], x0[1], x0[2], color = colA, arrow_length_ratio=0.2, linewidths = 1.0 )
    ax.set_box_aspect([1,1,1], zoom = sphereZoom)

def plotK0(x0, pathPlots = None, name = None, figNum = None):
    '''
    Plot the original vector x0 in 3D
    '''
    if figNum is None:
            ax = plt.figure().add_subplot(projection='3d')
    else:
        ax = fig.add_subplot(*figNum, projection='3d')
    ax.quiver(0, 0, 0, x0[0], x0[1], x0[2], color = colA, arrow_length_ratio=0.2, linewidths = 1.0 )
    ax.set_box_aspect([1,1,1], zoom = sphereZoom)
    plotPlotSphere(ax) # Plot the sphere
    ax.set_box_aspect([1,1,1], zoom = sphereZoom)
    ax.set_title(r'$x_{0}$', fontsize = 15)
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    ax.set_zlim([-1, 1])
    ax.tick_params(left=False, bottom=False, right = False)
    plt.axis('off')
    if pathPlots is not None:
        plt.savefig(pathPlots + "x0_" + name + ".png", dpi = 400, bbox_inches='tight')

def getK1(x0):
    '''
    Apply once Kac's random walk to x0, return the new vector
    '''
    K1 = np.zeros((nSamples, 3))
    for i in range(nSamples):
        K1[i, :] = givens_refrot_apply(x0, nSteps = 1, rng = np.random.default_rng(seed = i)).reshape(3)
    return K1

def plotK1(x0, pathPlots = None, name = None, figNum = None):
    '''
    Plot the nSamples vectors after one Kac rotation of x0
    '''
    if figNum is None:
        ax = plt.figure().add_subplot(projection='3d')
    else:
        ax = fig.add_subplot(*figNum, projection='3d')
    plotPlotSphere(ax) # Plot the sphere
    plotx0(ax, x0) # Plot the original vector x0
    # Now we apply Kac's random walk once to x0, and plot the nSamples resulting vectors
    K1 = getK1(x0)
    ax.scatter(K1[:, 0], K1[:, 1], K1[:, 2], color=teals[0], s=1.5, alpha=0.2, marker = 'o')
    ax.set_box_aspect([1,1,1], zoom = sphereZoom)
    ax.set_title(r'$K_{1}x_{0}$', fontsize = 15)
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    ax.set_zlim([-1, 1])
    ax.tick_params(left=False, bottom=False, right = False)
    plt.axis('off')
    if pathPlots is not None:
        plt.savefig(pathPlots + "K1x_" + name + ".png", dpi = 400, bbox_inches='tight')

def getK2(x0):
    '''
    Apply Kac's random walk once to each of the nSamples vectors in K1, return the new vectors
    '''
    K2 = np.zeros((nSamples, 3))
    for i in range(nSamples):
        K2[i, :] = givens_refrot_apply(x0, nSteps = 2, rng = np.random.default_rng(seed = i)).reshape(3)
    return K2

def plotK2(x0, pathPlots = None, name = None, figNum = None):
    '''
    Plot the nSamples vectors after one Kac rotation of x0
    '''
    if figNum is None:
        ax = plt.figure().add_subplot(projection='3d')
    else:
        ax = fig.add_subplot(*figNum, projection='3d')
    plotPlotSphere(ax) # Plot the sphere
    plotx0(ax, x0) # Plot the original vector x0
    # Now we apply Kac's random walk once to x0, and plot the nSamples resulting vectors
    K2 = getK2(x0)
    ax.scatter(K2[:, 0], K2[:, 1], K2[:, 2], color=teals[1], s=1.5, alpha=0.2, marker = 'o')
    ax.set_box_aspect([1,1,1], zoom = sphereZoom)
    ax.set_title(r'$K_{2}x_{0}$', fontsize = 15)
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    ax.set_zlim([-1, 1])
    ax.tick_params(left=False, bottom=False, right = False)
    plt.axis('off')
    if pathPlots is not None:
        plt.savefig(pathPlots + "K2x_" + name + ".png", dpi = 400, bbox_inches='tight')

def getK3(x0):
    '''
    Apply Kac's random walk three times
    '''
    K3 = np.zeros((nSamples, 3))
    for i in range(nSamples):
        K3[i, :] = givens_refrot_apply(x0, nSteps = 3, rng = np.random.default_rng(seed = i)).reshape(3)
    return K3

def plotK3(x0, pathPlots = None, name = None, figNum = None):
    '''
    Plot the nSamples vectors after three Kac rotation of x0
    '''
    if figNum is None:
        ax = plt.figure().add_subplot(projection='3d')
    else:
        ax = fig.add_subplot(*figNum, projection='3d')
    plotPlotSphere(ax) # Plot the sphere
    plotx0(ax, x0) # Plot the original vector x0
    # Now we apply Kac's random walk once to x0, and plot the nSamples resulting vectors
    K3 = getK3(x0)
    ax.scatter(K3[:, 0], K3[:, 1], K3[:, 2], color=teals[2], s=1.5, alpha=0.2, marker = 'o')
    ax.set_box_aspect([1,1,1], zoom = sphereZoom)
    ax.set_title(r'$K_{3}x_{0}$', fontsize = 15)
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    ax.set_zlim([-1, 1])
    ax.tick_params(left=False, bottom=False, right = False)
    plt.axis('off')
    if pathPlots is not None:
        plt.savefig(pathPlots + "K3x_" + name + ".png", dpi = 400, bbox_inches='tight')

def getK4(x0):
    '''
    Apply Kac's random walk four times
    '''
    K4 = np.zeros((nSamples, 3))
    for i in range(nSamples):
        K4[i, :] = givens_refrot_apply(x0, nSteps = 4, rng = np.random.default_rng(seed = i)).reshape(3)
    return K4

def plotK4(x0, pathPlots = None, name = None, figNum = None):
    '''
    Plot the nSamples vectors after four Kac rotation of x0
    '''
    if figNum is None:
        ax = plt.figure().add_subplot(projection='3d')
    else:
        ax = fig.add_subplot(*figNum, projection='3d')
    plotPlotSphere(ax) # Plot the sphere
    plotx0(ax, x0) # Plot the original vector x0
    # Now we apply Kac's random walk once to x0, and plot the nSamples resulting vectors
    K4 = getK4(x0)
    ax.scatter(K4[:, 0], K4[:, 1], K4[:, 2], color=teals[3], s=1.5, alpha=0.2, marker = 'o')
    ax.set_box_aspect([1,1,1], zoom = sphereZoom)
    ax.set_title(r'$K_{4}x_{0}$', fontsize = 15)
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    ax.set_zlim([-1, 1])
    ax.tick_params(left=False, bottom=False, right = False)
    plt.axis('off')
    if pathPlots is not None:
        plt.savefig(pathPlots + "K4x_" + name + ".png", dpi = 400, bbox_inches='tight')


def getK5(x0):
    '''
    Apply Kac's random walk four times
    '''
    K5 = np.zeros((nSamples, 3))
    for i in range(nSamples):
        K5[i, :] = givens_refrot_apply(x0, nSteps = 5, rng = np.random.default_rng(seed = i)).reshape(3)
    return K5

def plotK5(x0, pathPlots = None, name = None, figNum = None):
    '''
    Plot the nSamples vectors after five Kac rotation of x0
    '''
    if figNum is None:
        ax = plt.figure().add_subplot(projection='3d')
    else:
        ax = fig.add_subplot(*figNum, projection='3d')
    plotPlotSphere(ax) # Plot the sphere
    plotx0(ax, x0) # Plot the original vector x0
    # Now we apply Kac's random walk once to x0, and plot the nSamples resulting vectors
    K5 = getK5(x0)
    ax.scatter(K5[:, 0], K5[:, 1], K5[:, 2], color=teals[4], s=1.5, alpha=0.2, marker = 'o')
    ax.set_box_aspect([1,1,1], zoom = sphereZoom)
    ax.set_title(r'$K_{5}x_{0}$', fontsize = 15)
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    ax.set_zlim([-1, 1])
    ax.tick_params(left=False, bottom=False, right = False)
    plt.axis('off')
    if pathPlots is not None:
        plt.savefig(pathPlots + "K5x_" + name + ".png", dpi = 400, bbox_inches='tight')


def sample_uniform(n, rng):
    x = rng.standard_normal((n, 3))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def plotCoordinateProjections(K, directions = None, pathPlots = None, name = None, figNum = None, legend = True):
    '''
    Histogram plot of 
    '''
    if figNum is None:
        ax = plt.figure().add_subplot()
    else:
        ax = fig.add_subplot(*figNum)
    if directions is None:
        rng = np.random.default_rng(166297)
        directions = sample_uniform(3, rng)
    bins = np.linspace(-1, 1, 21)
    ns = ['x', 'y', 'z']
    cols_xyz = [rose[0], rose[2], rose[4]]
    cols_rnad = [mustard[0], mustard[2], mustard[4]]
    for i in range(3):
        ax.hist(K[:, i], bins=bins, density=True, histtype="step", label=ns[i], color=cols_xyz[i])
    for i, d in enumerate(directions):
        ax.hist(K @ d, bins=bins, density=True, histtype="step", ls=":",
                label=f"random {i + 1}", color=cols_rnad[i])
    ax.axhline(0.5, color="k", ls="--", lw=1)
    ax.set_ylim([0, 4])
    ax.set(xlabel="Projection", ylabel="Density")
    if legend:
        ax.legend(fontsize=5, ncol=2, loc="upper left")

    if pathPlots is not None:
        plt.savefig(pathPlots + "K3x_" + name + ".png", dpi = 400, bbox_inches='tight')

def plotMollweide(K, pathPlots = None, name = None, figNum = None, col = None):
    '''
    Mollweide projection (equal area) map
    '''
    lon = np.arctan2(K[:, 1], K[:, 0])
    z = K[:, 2]
    if figNum is None:
        ax = plt.figure().add_subplot(projection='mollweide')
    else:
        ax = fig.add_subplot(*figNum, projection='mollweide')
    if col is None:
        col = teals[2]
    ax.scatter(lon, np.arcsin(z), s=1.5, alpha=0.2, color=col)
    ax.grid(True, alpha=0.3)
    ax.set_xticklabels([])
    if pathPlots is not None:
        plt.savefig(pathPlots + "K3x_" + name + "_mollweide.png", dpi = 400, bbox_inches='tight')


# def main() -> None:
x0_4 = np.array([0, 0, -1], dtype = np.float64) # Original vector x0
# global fig
fig = plt.figure(figsize=plt.figaspect(0.3))
nCols = 5
nRows = 3
directions = sample_uniform(3, np.random.default_rng(166297))

plotK1(x0_4, figNum = (nRows, nCols, 1))
K1 = getK1(x0_4)
plotMollweide(K1, figNum = (nRows, nCols, nCols + 1), col = teals[0])
plotCoordinateProjections(K1, figNum = (nRows, nCols, 2*nCols + 1), directions = directions, legend = False)

plotK2(x0_4, figNum = (nRows, nCols, 2))
K2 = getK2(x0_4)
plotMollweide(np.reshape(K2, (-1, 3)), figNum = (nRows, nCols, nCols + 2), col = teals[1])
plotCoordinateProjections(K2, figNum = (nRows, nCols, 2*nCols + 2), directions = directions, legend = False)

K3 = getK3(x0_4)
plotK3(x0_4, figNum = (nRows, nCols, 3))
plotMollweide(np.reshape(K3, (-1, 3)), figNum = (nRows, nCols, nCols + 3), col = teals[2])
plotCoordinateProjections(K3, figNum = (nRows, nCols, 2*nCols + 3), directions = directions, legend = False)

K4 = getK4(x0_4)
plotK4(x0_4, figNum = (nRows, nCols, 4))
plotMollweide(np.reshape(K4, (-1, 3)), figNum = (nRows, nCols, nCols + 4), col = teals[3])
plotCoordinateProjections(K4, figNum = (nRows, nCols, 2*nCols + 4), directions = directions, legend = False)

K5 = getK5(x0_4)
plotK5(x0_4, figNum = (nRows, nCols, 5))
plotMollweide(np.reshape(K5, (-1, 3)), figNum = (nRows, nCols, nCols + 5), col = teals[4])
plotCoordinateProjections(K5, figNum = (nRows, nCols, 2*nCols + 5), directions = directions, legend = False)

# The whole bottom row shares the same legend: put it once below all the plots
handles, labels = fig.axes[-1].get_legend_handles_labels()
fig.legend(handles, labels, loc = "upper center", bbox_to_anchor = (0.5, 0.0), ncol = len(labels),
           fontsize = 8, frameon = False)

# plt.subplots_adjust(wspace=-0.15, hspace=-0.15)
plt.savefig(pathPlots + "examplesRots2.png", dpi=400, bbox_inches="tight")
plt.show()


# if __name__ == "__main__":
#     main()