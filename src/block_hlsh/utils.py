import numpy as np
from numpy.linalg import norm
import os
import sys
from math import floor, sqrt
import matplotlib as mpl

# Utils


def lev_scoresi(Ai: np.array):
    '''
    Calculates the leverage scores of a sub matrix A
    '''
    mi = Ai.shape[0]
    lev_scoresi = [norm(Ai[i, :])**2 for i in range(mi)]
    return np.array(lev_scoresi)


def deep_transpose(X: np.array, size: int):
    '''
    Transposes a matrix. This is helpful when using mpi4py, when
    we want to scatter the columns of a matrix and not its rows.
    '''
    arrs = np.split(X, size, axis=1)
    # Flatten the sub-arrays
    raveled = [np.ravel(arr) for arr in arrs]
    # Join them back up into a 1D array
    return np.concatenate(raveled)

def colorFader(c1: str, c2: str, nCol: int): #fade (linear interpolate) from color c1 (at mix=0) to c2 (mix=1)
    if nCol == 1:
        return [c2]
    c1=np.array(mpl.colors.to_rgb(c1))
    c2=np.array(mpl.colors.to_rgb(c2))
    rg = np.arange(0, 1 + 1/(nCol ) , 1/(nCol-1))
    return [mpl.colors.to_hex( (1-r)*c1 + r*c2 ) for r in rg ]

def colorFader3(c1: str, c2: str, c3: str, nCol: int): #fade (linear interpolate) from color c1 (at mix=0) to c2 (mix=1)
    if nCol == 3:
        return [c1, c2, c3]
    else:
        n1 = floor(nCol/2)
        col1 = colorFader(c1, c2, n1)
        col2 = colorFader(c2, c3, nCol - n1 + 1)[1:]
        return col1 + col2

def fwht_mat(A, m1): 
    '''
    Apply hadamard matrix using the Fast Walsh–Hadamard Transform.
    '''
    h = 1
    while h < m1:
        for i in range(0, m1, h * 2):
            A[i:i+h, :], A[i+h:i+2*h, :] = A[i:i+h, :] + A[i+h:i+2*h, :], A[i:i+h, :] - A[i+h:i+2*h, :]
            # this is done to skip the loop (2-3x faster)
        h *= 2
    return A

# Disable printing
def blockPrint():
    sys.stdout = open(os.devnull, 'w')

# Restore printing
def enablePrint():
    sys.stdout = sys.__stdout__

# Local or Merlin7 run
def runFile(fName: str):
    '''
    Name of a results file for this run. If the script was called with the optional
    argument --merlin (cluster run) returns fName with _Merlin before the extension,
    e.g. ./data/x.json -> ./data/x_Merlin.json. Otherwise (local run) returns fName.
    '''
    if '--merlin' not in sys.argv[1:]:
        return fName
    root, ext = os.path.splitext(fName)
    return root + '_Merlin' + ext


def wesAndersonColors():
    '''
    Wes Anderson colors for plots.
    '''
    c_WA = ['#980017', '#A5021D', '#E20032', '#CF3E23', '#D44C00', '#E17300', '#F29900', '#F7BC00', '#E3C300', '#AA9226',
            '#C37698', '#FE757D', '#EF9684', '#E2CEAB', '#DCD2C8', '#F4C251', '#D48C42', '#996E1F', '#74491F', '#3F2B12',
             '#2F88A6', '#008E74', '#6C6E00', '#534658', '#2A2446', '#463A68', '#545A7E', '#4A7B89', '#63ABB9', '#A0C6D3' ]
    return c_WA

def darjeeling():
    '''
    Wes Anderson colors for plots, from Darjeeling Limited.
    By row:
    rust
    mustard
    teal
    sepia
    rose
    olive
    violet
    '''
    c_D = [ ['#F7C2B0', '#EF6A52', '#C2452B', '#8E2B14', '#561A0C'], 
            ['#F7DE96', '#EDB43A', '#CC9714', '#A87A00', '#6B4E05'],
            ['#C2E6EA', '#72BEC6', '#3A949E', '#1F6E78', '#12434A'],
            ['#D8C4AD', '#A89A8C', '#7C6D64', '#57483F', '#2E2622'], 
            ['#EBC3D3', '#C98BA6', '#9E5F7E', '#6E3D57', '#3F2133'],
            ['#DCE0B8', '#ABB27A', '#7E8A4A', '#56602E', '#313818'],
            ['#DCCFF9', '#B08EF6', '#8A62D6', '#6D3FB8', '#3E2470'] ]  
    return c_D
