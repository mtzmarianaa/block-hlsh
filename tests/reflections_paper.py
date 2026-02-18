import numpy as np
import matplotlib.pyplot as plt
from numpy.linalg import norm
import matplotlib as mpl
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.block_hlsh.utils import wesAndersonColors

# Plot by color: maroon violet, red, pink, mustard, green blue, dark green, dark grey blue, light blue
colors = ['#900C3F', '#ff0000', '#ff5272', '#FFC300', '#00bc94', '#007310', '#255f82', '#67e5e3']
cWA = wesAndersonColors()
colsRotLevs = [ cWA[0], cWA[2], cWA[4], cWA[6], cWA[10], cWA[11] ] # Warms
colA = cWA[20]
fig = plt.figure(figsize=plt.figaspect(2))
DEFAULT_PLOT_DIR = PROJECT_ROOT / "Figures" / "rotLevel"

nDisc = int(16*np.pi)

def getSphere():
    '''
    Parametrization of the sphere to be plotted in 3D
    '''
    u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:20j]
    x = np.cos(u)*np.sin(v)
    y = np.sin(u)*np.sin(v)
    z = np.cos(v)
    return x, y, z

def getDx(x0):
    '''
    Get Dx, where x0 is a unit vector, D is a diagonal rademacher
    '''
    xD = np.zeros((8, 3))
    xD[0, :] = [x0[0], x0[1], x0[2]]
    xD[1, :] = [-x0[0], x0[1], x0[2]]
    xD[2, :] = [x0[0], -x0[1], x0[2]]
    xD[3, :] = [x0[0], x0[1], -x0[2]]
    xD[4, :] = [-x0[0], -x0[1], x0[2]]
    xD[5, :] = [-x0[0], x0[1], -x0[2]]
    xD[6, :] = [x0[0], -x0[1], -x0[2]]
    xD[7, :] = [-x0[0], -x0[1], -x0[2]]
    return xD

def getRDx(dx):
    '''
    Get the points of the reflection of a point dx in the 3D space.
    '''
    xRot = np.zeros((6, 3))
    xRot[0, :] = [dx[0], dx[1], dx[2]]
    xRot[1, :] = [dx[0], dx[2], dx[1]]
    xRot[2, :] = [dx[1], dx[0], dx[2]]
    xRot[3, :] = [dx[1], dx[2], dx[0]]
    xRot[4, :] = [dx[2], dx[0], dx[1]]
    xRot[5, :] = [dx[2], dx[1], dx[0]]
    return xRot

def getAllRDx(x0):
    '''
    Get all the possible points of RDx, where x0 is a unit vector,
    R are rows of the identity matrix scattered at random and 
    D is a diagonal rademacher matrix.
    '''
    allRDx = np.zeros((8*6, 3))
    xD = getDx(x0)
    for i in range(8):
        xRot = getRDx(xD[i, :])
        allRDx[i*6:(i+1)*6, :] = xRot
    return allRDx

def oneGivens(Ai: np.array, nDisc = nDisc):
    '''
    Discretization of all posibilities of Givens rotations
    '''
    r = len(Ai)
    allGivs_here = np.zeros((nDisc, r))
    allGivs_here[:, 0] = Ai[0]
    allGivs_here[:, 1] = Ai[1]
    allGivs_here[:, 2] = Ai[2]
    a = np.arange(0, r, 2)
    b = np.arange(1, r, 2)
    theta_s = np.linspace(0, 2*np.pi, nDisc )
    cs, ss = np.cos(theta_s), np.sin(theta_s)
    for k in range(nDisc):
        c, s = cs[k], ss[k]
        for i in range(r//2):
            rowA = np.copy( Ai[a[i]] )
            rowB = np.copy( Ai[b[i]])
            allGivs_here[k, a[i]] = c*rowA + s*rowB
            allGivs_here[k, b[i]] = -s*rowA + c*rowB
    return allGivs_here

def plotDx(x0, pathPlots = None, name = None, figNum = None):
    x0 = x0/norm(x0)
    mpl.rcParams['axes3d.mouserotationstyle'] = 'trackball'
    if figNum is None:
        ax = plt.figure().add_subplot(projection='3d')
    else:
        ax = fig.add_subplot(*figNum, projection='3d')
    x, y, z = getSphere()
    ax.plot_wireframe(x, y, z, color=cWA[14], alpha=0.4, linewidths = 0.35)
    allDx = getDx(x0)
    for i in range(8):
        ax.scatter(allDx[i, 0], allDx[i, 1], allDx[i, 2], color=colsRotLevs[1], 
                   alpha = 1.0, marker = 'o', s = 16)
    # ax.scatter(x0[0], x0[1], x0[2], color='black', alpha = 1, marker = '*', s = 200)
    ax.quiver(0, 0, 0, x0[0], x0[1], x0[2], color = colA, arrow_length_ratio=0.2, linewidths = 1.0 )
    ax.set_box_aspect([1,1,1])
    # ax.set_title('$\Phi_{1}$ \n x0 = ' + str(np.round(x0, 2)), fontsize = 10)
    ax.set_title(r'$\Phi_{0}$', fontsize = 15)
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
        plt.savefig(pathPlots + "Dx_" + name + ".png", dpi = 400, bbox_inches='tight')
    
def plotRDx(x0, pathPlots = None, name = None, figNum = None):
    x0 = x0/norm(x0)
    mpl.rcParams['axes3d.mouserotationstyle'] = 'trackball'
    if figNum is None:
        ax = plt.figure().add_subplot(projection='3d')
    else:
        ax = fig.add_subplot(*figNum, projection='3d')
    x, y, z = getSphere()
    ax.plot_wireframe(x, y, z, color=cWA[14], alpha=0.4, linewidths = 0.35)
    allDx = getDx(x0)
    allRDx = getAllRDx(x0)
    # Plot all the rotations
    for i in range(8):
        ax.scatter(allRDx[i*8:(i+1)*8, 0], allRDx[i*8:(i+1)*8, 1], allRDx[i*8:(i+1)*8, 2], 
                   color=colsRotLevs[2], alpha = 1.0, marker = 'o', s = 16)
    # Plot the reflection reference points Dx
    for i in range(8):
        ax.scatter(allDx[i, 0], allDx[i, 1], allDx[i, 2], color=colsRotLevs[2], 
                   alpha = 1.0, marker = 'o', s = 16)
    # ax.scatter(x0[0], x0[1], x0[2], color='black', alpha = 1, marker = '*', s = 200)
    ax.quiver(0, 0, 0, x0[0], x0[1], x0[2], color = colA, arrow_length_ratio=0.2, linewidths = 1.0 )
    ax.set_box_aspect([1,1,1])
    # ax.set_title('$\Phi_{2}$ \n x0 = ' + str(np.round(x0, 2)), fontsize = 10)
    ax.set_title(r'$\Phi_{1}$', fontsize = 15)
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
        plt.savefig(pathPlots + "RDx_" + name + ".png", dpi = 400, bbox_inches='tight')

def plotGRDx(x0, pathPlots = None, name = None, figNum = None):
    x0 = x0/norm(x0)
    mpl.rcParams['axes3d.mouserotationstyle'] = 'trackball'
    if figNum is None:
        ax = plt.figure().add_subplot(projection='3d')
    else:
        ax = fig.add_subplot(*figNum, projection='3d')
    x, y, z = getSphere()
    ax.plot_wireframe(x, y, z, color=cWA[14], alpha=0.4, linewidths = 0.35)
    allRDx = getAllRDx(x0)
    allGivs = np.zeros((nDisc*allRDx.shape[0], 3))
    # For each RDx get the parametrization for all posible Givens rotations (discretized) and plot them
    for i in range(allRDx.shape[0]):
        allGivs[i*nDisc:(i+1)*nDisc, :] = oneGivens(allRDx[i, :])
        ax.scatter(allGivs[i*nDisc:(i+1)*nDisc, 0], allGivs[i*nDisc:(i+1)*nDisc, 1],
                     allGivs[i*nDisc:(i+1)*nDisc, 2], color=colsRotLevs[3], 
                     alpha = 0.8, marker = 'o', s = 14)
    # ax.scatter(x0[0], x0[1], x0[2], color='black', alpha = 1, marker = '*', s = 200)
    ax.quiver(0, 0, 0, x0[0], x0[1], x0[2], color = colA, arrow_length_ratio=0.2, linewidths = 1.0 )
    ax.set_box_aspect([1,1,1])
    # ax.set_title('$\Phi_{3}$ \n x0 = ' + str(np.round(x0, 2)), fontsize = 10)
    ax.set_title(r'$\Phi_{2}$', fontsize = 15)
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
        plt.savefig(pathPlots + "GRDx_" + name + ".png", dpi = 400, bbox_inches='tight')

def plotRGRDx(x0, pathPlots = None, name = None, figNum = None):
    x0 = x0/norm(x0)
    mpl.rcParams['axes3d.mouserotationstyle'] = 'trackball'
    if figNum is None:
        ax = plt.figure().add_subplot(projection='3d')
    else:
        ax = fig.add_subplot(*figNum, projection='3d')
    x, y, z = getSphere()
    ax.plot_wireframe(x, y, z, color=cWA[14], alpha=0.4, linewidths = 0.35)
    allRDx = getAllRDx(x0)
    allGivs = np.zeros((nDisc*allRDx.shape[0], 3))
    # For each RDx get the parametrization for all posible Givens rotations (discretized) and plot them
    for i in range(allRDx.shape[0]):
        allGivs[i*nDisc:(i+1)*nDisc, :] = oneGivens(allRDx[i, :])
        for k in range(nDisc):
            xRGRD = getRDx(allGivs[i*nDisc + k, :])
            ax.scatter(xRGRD[:, 0], xRGRD[:, 1], xRGRD[:, 2], color=colsRotLevs[4], 
                       alpha = 0.6, marker = 'o', s = 16)
    # ax.scatter(x0[0], x0[1], x0[2], color='black', alpha = 1, marker = '*', s = 200)
    ax.quiver(0, 0, 0, x0[0], x0[1], x0[2], color = colA, arrow_length_ratio=0.2, linewidths = 1.0 )
    ax.set_box_aspect([1,1,1])
    # ax.set_title('$\Phi_{4}$ \n x0 = ' + str(np.round(x0, 2)), fontsize = 10)
    ax.set_title(r'$\Phi_{3}$', fontsize = 15)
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
        plt.savefig(pathPlots + "RGRDx_" + name + ".png", dpi = 400, bbox_inches='tight')

def plotGRGRDx(x0, pathPlots = None, name = None, figNum = None):
    x0 = x0/norm(x0)
    mpl.rcParams['axes3d.mouserotationstyle'] = 'trackball'
    if figNum is None:
        ax = plt.figure().add_subplot(projection='3d')
    else:
        ax = fig.add_subplot(*figNum, projection='3d')
    x, y, z = getSphere()
    ax.plot_wireframe(x, y, z, color=cWA[14], alpha=0.4, linewidths = 0.35)
    allRDx = getAllRDx(x0)
    allGivs = np.zeros((nDisc*allRDx.shape[0], 3))
    # For each RDx get the parametrization for all posible Givens rotations (discretized) and plot them
    for i in range(allRDx.shape[0]):
        allGivs[i*nDisc:(i+1)*nDisc, :] = oneGivens(allRDx[i, :])
        for k in range(nDisc):
            xRGRD = getRDx(allGivs[i*nDisc + k, :])
            for j in range(xRGRD.shape[0]):
                xGRGRD = oneGivens(xRGRD[j, :], nDisc = int(nDisc/3))
                ax.scatter(xGRGRD[:, 0], xGRGRD[:, 1], xGRGRD[:, 2], color=colsRotLevs[5], 
                           alpha = 0.3, marker = 'o', s = 16)
    # ax.scatter(x0[0], x0[1], x0[2], color='black', alpha = 1, marker = '*', s = 200)
    ax.quiver(0, 0, 0, x0[0], x0[1], x0[2], color = colA, arrow_length_ratio=0.2, linewidths = 1.0 )
    ax.set_box_aspect([1,1,1])
    # ax.set_title('$\Phi_{5}$ \n x0 = ' + str(np.round(x0, 2)), fontsize = 10)
    ax.set_title(r'$\Phi_{4}$', fontsize = 15)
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
        plt.savefig(pathPlots + "RGRDx_" + name + ".png", dpi = 400, bbox_inches='tight')

######## TESTING SECTION
pathPlots = str(DEFAULT_PLOT_DIR) + "/"


# x0_0 = np.array([1, 2, 3])
# # plotDx(x0_0, pathPlots, "x0_0")
# # plotRDx(x0_0, pathPlots, "x0_0")
# # plotGRDx(x0_0, pathPlots, "x0_0")
# # plotRGRDx(x0_0, pathPlots, "x0_0")
# plotDx(x0_0, figNum = (5, 3, 1) )
# plotRDx(x0_0, figNum = (5, 3, 4) )
# plotGRDx(x0_0, figNum = (5, 3, 7) )
# plotRGRDx(x0_0, figNum = (5, 3, 10) )
# plotGRGRDx(x0_0, figNum = (5, 3, 13) )

# # x0_1 = np.array([0.1, 3, -18])
# # # plotDx(x0_1, pathPlots, "x0_1")
# # # plotRDx(x0_1, pathPlots, "x0_1")
# # # plotGRDx(x0_1, pathPlots, "x0_1")
# # # plotRGRDx(x0_1, pathPlots, "x0_1")
# # plotDx(x0_1, figNum = (5, 2, 2) )
# # plotRDx(x0_1, figNum = (5, 2, 7) )
# # plotGRDx(x0_1, figNum = (5, 2, 8) )
# # plotRGRDx(x0_1, figNum = (5, 2, 9) )
# # plotGRGRDx(x0_1, figNum = (5, 2, 10) )

# x0_2 = np.array([-1, 0, 0])
# # plotDx(x0_2, pathPlots, "x0_2")
# # plotRDx(x0_2, pathPlots, "x0_2")
# # plotGRDx(x0_2, pathPlots, "x0_2")
# # plotRGRDx(x0_2, pathPlots, "x0_2")
# plotDx(x0_2, figNum = (5, 3, 2) )
# plotRDx(x0_2, figNum = (5, 3, 5) )
# plotGRDx(x0_2, figNum = (5, 3, 8) )
# plotRGRDx(x0_2, figNum = (5, 3, 11) )
# plotGRGRDx(x0_2, figNum = (5, 3, 14) )

# x0_3 = np.array([1, 1, 1])
# # plotDx(x0_3, pathPlots, "x0_3")
# # plotRDx(x0_3, pathPlots, "x0_3")
# # plotGRDx(x0_3, pathPlots, "x0_3")
# # plotRGRDx(x0_3, pathPlots, "x0_3")
# plotDx(x0_3, figNum = (5, 3, 3) )
# plotRDx(x0_3, figNum = (5, 3, 6) )
# plotGRDx(x0_3, figNum = (5, 3, 9) )
# plotRGRDx(x0_3, figNum = (5, 3, 12) )
# plotGRGRDx(x0_3, figNum = (5, 3, 15) )
# plt.savefig(pathPlots + "examplesRots1.png", dpi = 400, bbox_inches='tight')


def main() -> None:
    DEFAULT_PLOT_DIR.mkdir(parents=True, exist_ok=True)
    x0_4 = np.array([0, 0, -1])
    global fig
    fig = plt.figure(figsize=plt.figaspect(0.3))
    plotDx(x0_4, figNum = (1, 5, 1))
    plotRDx(x0_4, figNum = (1, 5, 2))
    plotGRDx(x0_4, figNum = (1, 5, 3))
    plotRGRDx(x0_4, figNum = (1, 5, 4))
    plotGRGRDx(x0_4, figNum = (1, 5, 5))
    plt.subplots_adjust(wspace=-0.15, hspace=-0.15)
    plt.savefig(pathPlots + "examplesRots2.png", dpi=400, bbox_inches="tight")


if __name__ == "__main__":
    main()


# x0_4 = np.array([3, -2, 0.001])
# # plotDx(x0_4, pathPlots, "x0_4")
# # plotRDx(x0_4, pathPlots, "x0_4")
# # plotGRDx(x0_4, pathPlots, "x0_4")
# # plotRGRDx(x0_4, pathPlots, "x0_4")
# plotDx(x0_4)
# plotRDx(x0_4)
# plotGRDx(x0_4)
# plotRGRDx(x0_4)
# plotGRGRDx(x0_4)

# x0_5 = np.array([2, -2, 0.0001])
# # plotDx(x0_5, pathPlots, "x0_5")
# # plotRDx(x0_5, pathPlots, "x0_5")
# # plotGRDx(x0_5, pathPlots, "x0_5")
# # plotRGRDx(x0_5, pathPlots, "x0_5")
# plotDx(x0_5)
# plotRDx(x0_5)
# plotGRDx(x0_5)
# plotRGRDx(x0_5)
# plotGRGRDx(x0_5)

# x0_6 = np.array([2, -2, 0])
# # plotDx(x0_6, pathPlots, "x0_6")
# # plotRDx(x0_6, pathPlots, "x0_6")
# # plotGRDx(x0_6, pathPlots, "x0_6")
# # plotRGRDx(x0_6, pathPlots, "x0_6")
# plotDx(x0_6)
# plotRDx(x0_6)
# plotGRDx(x0_6)
# plotRGRDx(x0_6)
# plotGRGRDx(x0_6)

# x0_7 = np.array([2, 0, -2])
# # plotDx(x0_7, pathPlots, "x0_7")
# # plotRDx(x0_7, pathPlots, "x0_7")
# # plotGRDx(x0_7, pathPlots, "x0_7")
# # plotRGRDx(x0_7, pathPlots, "x0_7")
# plotDx(x0_7)
# plotRDx(x0_7)
# plotGRDx(x0_7)
# plotRGRDx(x0_7)
# plotGRGRDx(x0_7)

# x0_8 = np.array([3, 1, 0])
# # plotDx(x0_8, pathPlots, "x0_8")
# # plotRDx(x0_8, pathPlots, "x0_8")
# # plotGRDx(x0_8, pathPlots, "x0_8")
# # plotRGRDx(x0_8, pathPlots, "x0_8")
# plotDx(x0_8)
# plotRDx(x0_8)
# plotGRDx(x0_8)
# plotRGRDx(x0_8)
# plotGRGRDx(x0_8)

# plt.close("all")
