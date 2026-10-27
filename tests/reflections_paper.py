import numpy as np
import matplotlib.pyplot as plt
from numpy.linalg import norm
import matplotlib as mpl
import sys
from pathlib import Path
from src.block_hlsh.lsh_blocks import kac_apply

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.block_hlsh.utils import darjeeling

# Plot by color: teals from darjeeling
c_D = darjeeling()
teals = c_D[2] # Teals
colA = c_D[0][2] # Rust for the original vector x0
pathPlots = "/Users/mmartine/Library/Mobile Documents/com~apple~CloudDocs/Documents/"
pathPlots += "Documents-MarianasMacBookPro/EPFL/Block HRHT/Figures/KacsWalk/"

nDisc = int(16*np.pi)
nSamples = 1000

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
    ax.set_box_aspect([1,1,1])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])

def plotx0(ax, x0):
    '''
    Plot the original vector x0 in 3D
    '''
    ax.quiver(0, 0, 0, x0[0], x0[1], x0[2], color = colA, arrow_length_ratio=0.2, linewidths = 1.0 )
    ax.set_box_aspect([1,1,1])

def plotK0(x0, pathPlots = None, name = None, figNum = None):
    '''
    Plot the original vector x0 in 3D
    '''
    if figNum is None:
            ax = plt.figure().add_subplot(projection='3d')
    else:
        ax = fig.add_subplot(*figNum, projection='3d')
    ax.quiver(0, 0, 0, x0[0], x0[1], x0[2], color = colA, arrow_length_ratio=0.2, linewidths = 1.0 )
    ax.set_box_aspect([1,1,1])
    plotPlotSphere(ax) # Plot the sphere
    ax.set_box_aspect([1,1,1])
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
        K1[i, :] = kac_apply(x0, nSteps = 1, rng = np.random.default_rng(seed = i)).reshape(3)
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
    ax.scatter(K1[:, 0], K1[:, 1], K1[:, 2], color=teals[0], s=5, alpha=1.0, marker = 'o')
    ax.set_box_aspect([1,1,1])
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

def getK2(K1):
    '''
    Apply Kac's random walk once to each of the nSamples vectors in K1, return the new vectors
    '''
    K2 = np.zeros((nSamples, nSamples, 3))
    for i1 in range(nSamples):
        for i2 in range(nSamples):
            K2[i1, i2, :] = kac_apply(K1[i1, :].reshape(3, 1), nSteps = 1, rng = np.random.default_rng(seed = i2*nSamples + i1)).reshape(3)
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
    K1 = getK1(x0)
    # We apply Kac's walk one more time
    K2 = getK2(K1)
    for i1 in range(nSamples):
        ax.scatter(K2[i1, :, 0], K2[i1, :, 1], K2[i1, :, 2], color=teals[2], s=5, alpha=0.5, marker = 'o')
    ax.set_box_aspect([1,1,1])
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

def getK3(K2):
    '''
    Apply Kac's random walk once to each of the nSamples vectors in K2, return the new vectors
    '''
    K3 = np.zeros((nSamples, nSamples, nSamples, 3))
    for i1 in range(nSamples):
        for i2 in range(nSamples):
            for i3 in range(nSamples):
                K3[i1, i2, i3, :] = kac_apply(K2[i1, i2, :].reshape(3, 1), nSteps = 1, rng = np.random.default_rng(seed = i3*nSamples + i2*nSamples + i1)).reshape(3)
    return K3


# def main() -> None:
x0_4 = np.array([0, 0, -1], dtype = np.float64) # Original vector x0
# global fig
fig = plt.figure(figsize=plt.figaspect(0.3))
plotK0(x0_4, figNum = (1, 3, 1))
plotK1(x0_4, figNum = (1, 3, 2))
plotK2(x0_4, figNum = (1, 3, 3))
plt.subplots_adjust(wspace=-0.15, hspace=-0.15)
plt.savefig(pathPlots + "examplesRots2.png", dpi=400, bbox_inches="tight")
plt.show()


# if __name__ == "__main__":
#     main()