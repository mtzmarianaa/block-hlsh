import numpy as np
import matplotlib.pyplot as plt
from numpy.linalg import norm
import matplotlib as mpl

# Plot by color: maroon violet, red, pink, mustard, green blue, dark green, dark grey blue, light blue
colors = ['#900C3F', '#ff0000', '#ff5272', '#FFC300', '#00bc94', '#007310', '#255f82', '#67e5e3']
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

def oneGivens(Ai: np.array):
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

def plotDx(x0, pathPlots = None, name = None):
    x0 = x0/norm(x0)
    mpl.rcParams['axes3d.mouserotationstyle'] = 'trackball'
    ax = plt.figure().add_subplot(projection='3d')
    x, y, z = getSphere()
    ax.plot_wireframe(x, y, z, color="#8b8b8b", alpha=0.15)
    allDx = getDx(x0)
    for i in range(8):
        ax.scatter(allDx[i, 0], allDx[i, 1], allDx[i, 2], color=colors[i], 
                   alpha = 0.8, marker = 'v', s = 50)
    ax.scatter(x0[0], x0[1], x0[2], color='black', alpha = 1, marker = '*', s = 200)
    ax.set_box_aspect([1,1,1])
    ax.set_title('Dx, x0 = ' + str(np.round(x0, 2)))
    if pathPlots is not None:
        plt.savefig(pathPlots + "Dx_" + name + ".png", dpi = 400)
    
def plotRDx(x0, pathPlots = None, name = None):
    x0 = x0/norm(x0)
    mpl.rcParams['axes3d.mouserotationstyle'] = 'trackball'
    ax = plt.figure().add_subplot(projection='3d')
    x, y, z = getSphere()
    ax.plot_wireframe(x, y, z, color="#8b8b8b", alpha=0.15)
    allDx = getDx(x0)
    allRDx = getAllRDx(x0)
    # Plot all the rotations
    for i in range(8):
        ax.scatter(allRDx[i*8:(i+1)*8, 0], allRDx[i*8:(i+1)*8, 1], allRDx[i*8:(i+1)*8, 2], 
                   color=colors[i], alpha = 0.4, marker = 'o', s = 25)
    # Plot the reflection reference points Dx
    for i in range(8):
        ax.scatter(allDx[i, 0], allDx[i, 1], allDx[i, 2], color=colors[i], 
                   alpha = 0.8, marker = 'v', s = 50)
    ax.scatter(x0[0], x0[1], x0[2], color='black', alpha = 1, marker = '*', s = 200)
    ax.set_box_aspect([1,1,1])
    ax.set_title('RDx' + str(np.round(x0, 2)))
    if pathPlots is not None:
        plt.savefig(pathPlots + "RDx_" + name + ".png", dpi = 400)

def plotGRDx(x0, pathPlots = None, name = None):
    x0 = x0/norm(x0)
    mpl.rcParams['axes3d.mouserotationstyle'] = 'trackball'
    ax = plt.figure().add_subplot(projection='3d')
    x, y, z = getSphere()
    ax.plot_wireframe(x, y, z, color="#8b8b8b", alpha=0.15)
    allRDx = getAllRDx(x0)
    allGivs = np.zeros((nDisc*allRDx.shape[0], 3))
    # For each RDx get the parametrization for all posible Givens rotations (discretized) and plot them
    for i in range(allRDx.shape[0]):
        allGivs[i*nDisc:(i+1)*nDisc, :] = oneGivens(allRDx[i, :])
        ax.scatter(allGivs[i*nDisc:(i+1)*nDisc, 0], allGivs[i*nDisc:(i+1)*nDisc, 1],
                     allGivs[i*nDisc:(i+1)*nDisc, 2], color=colors[i//6], 
                     alpha = 0.4, marker = '.', s = 10)
    ax.scatter(x0[0], x0[1], x0[2], color='black', alpha = 1, marker = '*', s = 200)
    ax.set_box_aspect([1,1,1])
    ax.set_title('GRDx' + str(np.round(x0, 2)))
    if pathPlots is not None:
        plt.savefig(pathPlots + "GRDx_" + name + ".png", dpi = 400)

def plotRGRDx(x0, pathPlots = None, name = None):
    x0 = x0/norm(x0)
    mpl.rcParams['axes3d.mouserotationstyle'] = 'trackball'
    ax = plt.figure().add_subplot(projection='3d')
    x, y, z = getSphere()
    ax.plot_wireframe(x, y, z, color="#8b8b8b", alpha=0.15)
    allRDx = getAllRDx(x0)
    allGivs = np.zeros((nDisc*allRDx.shape[0], 3))
    # For each RDx get the parametrization for all posible Givens rotations (discretized) and plot them
    for i in range(allRDx.shape[0]):
        allGivs[i*nDisc:(i+1)*nDisc, :] = oneGivens(allRDx[i, :])
        for k in range(nDisc):
            xRGRD = getRDx(allGivs[i*nDisc + k, :])
            ax.scatter(xRGRD[:, 0], xRGRD[:, 1], xRGRD[:, 2], color=colors[i//6], 
                       alpha = 0.4, marker = '.', s = 10)
    ax.scatter(x0[0], x0[1], x0[2], color='black', alpha = 1, marker = '*', s = 200)
    ax.set_box_aspect([1,1,1])
    ax.set_title('RGRDx distribution ' + str(np.round(x0, 2)))
    if pathPlots is not None:
        plt.savefig(pathPlots + "RGRDx_" + name + ".png", dpi = 400)

######## TESTING SECTION
pathPlots = "/Users/mmartine/Library/Mobile Documents/"
pathPlots += "com~apple~CloudDocs/Documents/Documents - Mariana’s MacBook Pro/"
pathPlots += "EPFL/Block HRHT/Figures/RGRDx distribution/"


x0_0 = np.array([1, 2, 3])
# plotDx(x0_0, pathPlots, "x0_0")
# plotRDx(x0_0, pathPlots, "x0_0")
# plotGRDx(x0_0, pathPlots, "x0_0")
# plotRGRDx(x0_0, pathPlots, "x0_0")
plotDx(x0_0)
plotRDx(x0_0)
plotGRDx(x0_0)
plotRGRDx(x0_0)

x0_1 = np.array([0.1, 3, -18])
# plotDx(x0_1, pathPlots, "x0_1")
# plotRDx(x0_1, pathPlots, "x0_1")
# plotGRDx(x0_1, pathPlots, "x0_1")
# plotRGRDx(x0_1, pathPlots, "x0_1")
plotDx(x0_1)
plotRDx(x0_1)
plotGRDx(x0_1)
plotRGRDx(x0_1)

x0_2 = np.array([-1, 0, 0])
# plotDx(x0_2, pathPlots, "x0_2")
# plotRDx(x0_2, pathPlots, "x0_2")
# plotGRDx(x0_2, pathPlots, "x0_2")
# plotRGRDx(x0_2, pathPlots, "x0_2")
plotDx(x0_2)
plotRDx(x0_2)
plotGRDx(x0_2)
plotRGRDx(x0_2)

x0_3 = np.array([1, 1, 1])
# plotDx(x0_3, pathPlots, "x0_3")
# plotRDx(x0_3, pathPlots, "x0_3")
# plotGRDx(x0_3, pathPlots, "x0_3")
# plotRGRDx(x0_3, pathPlots, "x0_3")
plotDx(x0_3)
plotRDx(x0_3)
plotGRDx(x0_3)
plotRGRDx(x0_3)

x0_4 = np.array([3, -2, 0.001])
# plotDx(x0_4, pathPlots, "x0_4")
# plotRDx(x0_4, pathPlots, "x0_4")
# plotGRDx(x0_4, pathPlots, "x0_4")
# plotRGRDx(x0_4, pathPlots, "x0_4")
plotDx(x0_4)
plotRDx(x0_4)
plotGRDx(x0_4)
plotRGRDx(x0_4)

x0_5 = np.array([2, -2, 0.0001])
# plotDx(x0_5, pathPlots, "x0_5")
# plotRDx(x0_5, pathPlots, "x0_5")
# plotGRDx(x0_5, pathPlots, "x0_5")
# plotRGRDx(x0_5, pathPlots, "x0_5")
plotDx(x0_5)
plotRDx(x0_5)
plotGRDx(x0_5)
plotRGRDx(x0_5)

x0_6 = np.array([2, -2, 0])
# plotDx(x0_6, pathPlots, "x0_6")
# plotRDx(x0_6, pathPlots, "x0_6")
# plotGRDx(x0_6, pathPlots, "x0_6")
# plotRGRDx(x0_6, pathPlots, "x0_6")
plotDx(x0_6)
plotRDx(x0_6)
plotGRDx(x0_6)
plotRGRDx(x0_6)

x0_7 = np.array([2, 0, -2])
# plotDx(x0_7, pathPlots, "x0_7")
# plotRDx(x0_7, pathPlots, "x0_7")
# plotGRDx(x0_7, pathPlots, "x0_7")
# plotRGRDx(x0_7, pathPlots, "x0_7")
plotDx(x0_7)
plotRDx(x0_7)
plotGRDx(x0_7)
plotRGRDx(x0_7)

x0_8 = np.array([3, 1, 0])
# plotDx(x0_8, pathPlots, "x0_8")
# plotRDx(x0_8, pathPlots, "x0_8")
# plotGRDx(x0_8, pathPlots, "x0_8")
# plotRGRDx(x0_8, pathPlots, "x0_8")
plotDx(x0_8)
plotRDx(x0_8)
plotGRDx(x0_8)
plotRGRDx(x0_8)

plt.close("all")


