# Creates the necessary test matrices. The prefix V indicates orthogonal
# testing matrices, the prefix A indicates non orthogonal testing matrices

import numpy as np
from numpy.linalg import svd, qr, norm
import scipy
from scripts.gen_mnist import createMNISTMatrix
from scripts.gen_YPMSD import createYPMSDMatrix, read_data
from scripts.gen_YPMSD import read_data as read_data_YPMSD
from scripts.gen_mnist import read_data as read_data_MNIST
from math import sqrt
import mat73
import imageio

def createTestMatrices(m,n, tests = "all", mode = "orth"):
    '''
    Function to create a set of test matrices with specified dimensions mxn.
    If tests is set to all then all of the test matrices below are created. Otherwise
    tests should be a list of numbers for which the test matrices should be created. 
    Also returns a list with the description of the matrices created.
    IN:
         :param m, int: number of rows desired
         :param n, int: number of columns
         :param tests string, list: the matrices that should be created
         :param mode string: if the test matrices should be orthogonal or not
    '''
    if type(tests) == str:
        tests = [1,  2,  3,  4,  5,  6,  7,  8,  9, 10,
                 11, 12, 13, 14, 15, 16, 17,
                 31, 32, 33, 34, 35, 36, 37, 38, 39]
    if mode == "orth":
        pref = "V"
    else:
        pref = "A"
    listMat = []
    listDes = []
    for i in range(len(tests)):
        func_name = "create_" + pref + str(tests[i])
        V, dec = globals()[func_name](m,n)
        listMat += [V]
        listDes += [dec]
    return listMat, listDes

def create_V1(m,n):
    '''
    Test matrix 1: rows of the identity matrix scattered
    evenly on a zero matrix. There is a row of the identity 
    matrix every m/n rows.
    '''
    E1 = np.eye(n,n)
    V1 = np.zeros((m,n))
    ind = np.arange(0, m, int(m/n))
    V1[ind, :] = E1
    return V1, "Rows of identity matrix scattered evenly"

def create_V2(m,n, seed = 123):
    '''
    Test matrix 2: left singular vectors of a Gaussian matrix.
    '''
    np.random.seed(seed)
    G = np.random.normal(size = (m,n))
    V2, _, _ = svd(G, full_matrices=False)
    return V2, "U from svd of a Gaussian matrix"

def create_V3(m,n):
    '''
    Test matrix 3: first columns of the mxm discret cosine transform 
    matrix (DCT)
    '''
    D = scipy.fft.dct(np.eye(m), axis = 0, norm='ortho')
    V3 = D[:, 0:n]
    return V3, "First columns of a DCT"

def create_V4(m,n):
    '''
    Test matrix 4: rows of the nxn DCT matrix scattered evenly across
    a zero matrix. There is a row of the DCT every m/n rows.
    '''
    ind = np.arange(0, m, int(m/n))
    E2 = scipy.fft.dct(np.eye(n), axis = 0, norm='ortho')
    V4 = np.zeros((m,n))
    V4[ind, :] = E2
    return V4, "Rows of the DCT scattered evenly"

def create_V5(m,n):
    '''
    Test matrix 5: left singular vectors of the MNIST data set.
    '''
    A = createMNISTMatrix(m, 'mnist')
    A = A[0:m, 0:n]
    print(A.shape)
    V5, _, _ = svd(A, full_matrices=False)
    return V5, "First columns from MNIST data set"

def create_V6(m,n, seed = 1997):
    '''
    Test matrix 6: scattering rows "at random" from the identity matrix.
    There are rows of the nxn identity matrix scattered at random rows
    of the zero mxn matrix.
    '''
    E1 = np.eye(n,n)
    np.random.seed(seed)
    ind = np.random.choice(np.arange(m), size = n, replace = False)
    V6 = np.zeros((m,n))
    V6[ind, :] = E1
    return V6, "Rows of nxn identity scattered at random"

def create_V7(m,n):
    '''
    Test matrix 7: blocks of the left singular vectors of the nxn MNIST
    data set concatenated. The blocks are scaled in such way that the leverage
    scores of the resulting matrix are increasing (no zero leverage scores)
    '''
    space = int(m/n)
    weights = np.exp(np.arange(1,2*space, 2))
    weights = np.sqrt(weights/np.sum(weights))
    A = createMNISTMatrix(n, 'mnist')
    V7 = np.zeros((m,n))
    for i in range(space):
        V7[i*n:(i+1)*n, :] = weights[i]*A
    V7, _, _ = svd(V7, full_matrices=False)
    return V7, "Scaled blocks of MNIST data set"

def create_V8(m,n, seed = 1998):
    '''
    Test matrix 8: the left singular vectors of the nxn MNIST 
    data set are scaled in such way that we have very small leverage
    scores and also very large ones. Rows of this matrix are scattered
    at random along the mxn zero matrix.
    '''
    A = createMNISTMatrix(n, 'mnist')
    A, _, _ = svd(A, full_matrices=False)
    space = int(m/n)
    weights = np.exp(np.arange(1,2*space, 2))
    weights = np.sqrt(weights/np.sum(weights))
    V8 = np.zeros((m,n))
    for i in range(space):
        V8[i*n:(i+1)*n, :] = weights[i]*A
    np.random.seed(seed)
    ind = np.random.choice(np.arange(m), size = m, replace = False)
    V8[ind, :] = V8
    return V8, "Blocks of MNIST scattered at random"

def create_V9(m,n):
    '''
    Test matrix 9: the left singular vectors of the mxn Vandermonde 
    matrix built by using Legendre nodes.
    '''
    x, _ = np.polynomial.legendre.leggauss(m)
    Vand = np.vander(x, N = n)
    V9, _, _ = svd(Vand, full_matrices=False)
    return V9, "Vandermonde Legendre nodes"

def create_V10(m,n):
    '''
    Test matrix 10: left singular vectors of the mxn matrix built
    by evaluating the Legendre polynomials up to degree n at m points
    evenly spaced in [-1,1].
    '''
    V10 = np.zeros((m,n))
    x = np.linspace(-1, 1, m)
    for i in range(n):
        V10[:, i] = scipy.special.eval_legendre(i, x)
    V10, _, _ = svd(V10, full_matrices=False)
    return V10, "Legendre polynomials evaluation"

def create_V11(m,n):
    '''
    Test matrix 11: left singular vectors of blocks of the (n/2)x(n/2)
    matrix built buy evaluating the Legendre polynomials of degree up
    to (n/2) at n evenly spaced points on [-1,1]
    '''
    n_h = int(n/2)
    V11 = np.zeros((m, n))
    V11_block = np.zeros((n, n))
    x = np.linspace(-1, 1, n)
    for i in range(n):
        V11_block[:, i] = scipy.special.eval_legendre(i, x)
    V11_block, _, _ = svd(V11_block)
    V11_2block = np.zeros((2*n, n))
    V11_2block[0:n_h, :] = V11_block[0:n_h, :]
    V11_2block[n:3*n_h, :] = V11_block[n_h:, :]
    for i in range(int(m/(2*n))):
        V11[i*2*n:(i+1)*2*n, :] = V11_2block
    V11 = 1/(norm(V11[:, 0]))*V11
    return V11, "Legendre evaluation by blocks"

def create_V12(m,n):
    '''
    Test matrix 12: block diagonal matrix, all 1
    '''
    sh = int(m/n)
    A = np.diag(n*[1/sqrt(sh)])
    V12 = np.zeros((m,n))
    for i in range(sh):
        V12[i*n:(i+1)*n, :] = A
    return V12, "Block diagonals"

def create_V13(m,n):
    '''
    Test matrix 13: alternating blocks of the DCT and DST with blocks of zeros. 
    The blocks of zeros are periodic, i.e. periodic zero leverage scores.
    '''
    sh = int(m/(2*n))
    A = np.zeros((2*n, n))
    B = np.zeros((2*n, n))
    V13 = np.zeros((m,n))
    for i in range(0, sh, 2):
        AA = scipy.fft.dct(np.eye(2*n - 100), axis = 0, norm = 'ortho')
        BB = scipy.fft.dst(np.eye(2*n - 100), axis = 0, norm = 'ortho')
        A[0:(2*n - 100), :] = AA[:, 0:n]
        B[0:(2*n - 100), :] = BB[:, 0:n]
        V13[i*2*n:(i+1)*2*n, :] = 1/sqrt(2)*A
        V13[(i+1)*2*n:(i+2)*2*n, :] = 1/sqrt(2)*B
    V13 = 1/sqrt(sh/2)*V13
    return V13, "Blocks of periodic orthogonal, periodic zero leverage scores"

def create_V14(m,n, rep = 2):
    '''
    Test matrix 14: blocks of repeated 3 rows of the identity matrix.
    Every n-1 rows there are two rows from the nxn identity matrix.
    '''    
    V14 = np.zeros((m,n))
    step = m//n
    for i in range(n):
        V14[i*step:(i*step + rep), i] = 1/sqrt(rep)
    return V14, "Repeated " + str(rep) + " rows identity scattered in m//n blocks"

def create_V15(m,n):
    '''
    Test matrix 15: blocks of repeated 4 rows of the identity matrix.
    Every n-1 rows there are four rows from the nxn identity matrix.
    '''
    V15, txt = create_V14(m,n, rep = 4)
    return V15, txt

def create_V16(m,n):
    '''
    Test matrix 16: blocks of repeated 10 rows of the identity matrix.
    Every n-1 rows there are ten rows from the nxn identity matrix.
    '''
    V16, txt = create_V14(m,n, rep = 10)
    return V16, txt

def create_V17(m,n):
    '''
    Test matrix 17: blocks of repeated 12 rows of the identity matrix.
    Every n-1 rows there are ten rows from the nxn identity matrix.
    '''
    V17, txt = create_V14(m,n, rep = 12)
    return V17, txt

def create_V18(m,n):
    '''
    Test matrix 18: blocks of repeated 14 rows of the identity matrix.
    Every n-1 rows there are ten rows from the nxn identity matrix.
    '''
    V18, txt = create_V14(m,n, rep = 14)
    return V18, txt

def create_V19(m,n):
    '''
    Test matrix 19: blocks of repeated 16 rows of the identity matrix.
    Every n-1 rows there are 16 rows from the nxn identity matrix.
    '''
    V19, txt = create_V14(m,n, rep = 16)
    return V19, txt

def create_V20(m,n, p = 4, q = 1, seed = 19):
    '''
    Test matrix 20: Aligned right singular vectors, 
    pairwise orthogonal right singular vectors not canonical.
    These right and left singular vectors are taken at random.
    '''
    if m//p > n:
        mode = 'reduced'
    else:
        mode = 'complete'
    np.random.seed(seed + 2)
    U = np.random.normal(size = (m//p, n//p))
    U, _, = qr(U, mode = mode)
    Sigma = np.diag([q**(i/2) for i in range(n//p)])
    V = np.eye(n)
    np.random.seed(seed)
    ind = np.random.choice(np.arange(n), size = n, replace = False)
    V[ind, :] = V
    A = np.zeros((m,n))
    for i in range(p):
        A[i*(m//p):(i+1)*(m//p), :] = U@Sigma@V[i*(n//p):(i+1)*(n//p), :]
    return A, "aligned right singular vectors, pairwise orthogonal right singular vectors"



def create_V31(m,n):
    '''
    Test matrix 31: left singular matrix from k49_norm_10NN from suitesparse.
    '''
    mat_suitsparse = mat73.loadmat("./data/testMatrices/k49_norm_10NN.mat")
    A = mat_suitsparse['Problem']['A'].toarray()
    V31, _, _ = svd( A[0:m, 0:n], full_matrices = False  ) # Get the submatrix of the dimensions we want
    V31 = V31[:, 0:n]
    return V31, "k49_norm_10NN"

def create_V32(m,n):
    '''
    Test matrix 32: left singular matrix from Goodwin_071 from suitesparse.
    Finite element discretization of the Navier-Stokes and similar
    transport equations on various geometries from Ralph Goodwin.
    '''
    mat_suitsparse = mat73.loadmat("./data/testMatrices/Goodwin_071.mat")
    A = mat_suitsparse['Problem']['A'].toarray()
    V32, _, _ = svd(A[0:m, 0:n], full_matrices = False ) # Get the submatrix of the dimensions we want
    V32 = V32[:, 0:n]
    return V32, "Goodwin_071"

def create_V33(m,n):
    '''
    Test matrix 33: left singular matrix from windtunnel_evap3d from suitesparse.
    '''
    mat_suitsparse = mat73.loadmat("./data/testMatrices/windtunnel_evap3d.mat")
    A = mat_suitsparse['Problem']['A'].toarray()
    V33, _, _ = svd( A[0:m, 0:n], full_matrices = False ) # Get the submatrix of the dimensions we want
    V33 = V33[:, 0:n]
    return V33, "windtunnel_evap3d"

def create_V34(m,n):
    '''
    Test matrix 34: left singular matrix from Vico-Greengard. The following parameters
    were used in the code to generate such matrix: 
         nlam = 5 # = diam*k/2pi
         d = 2
         k = 4*np.pi*nlam/np.sqrt(2)
         N = int(np.ceil(3*k))
         h = 1/N # Grid spacing
         L = 1.5 # A little bigger than sqrt(d)
    '''
    A = np.loadtxt( './data/testMatrices/VG_mat1.csv', delimiter=",", dtype=complex)
    A = np.real(A)
    V34, _, _ = svd( A[0:m, 0:n] ) # Get the submatrix of the dimensions we want
    V34 = V34[:, 0:n]
    return V34, "Vico-Greengard"

def create_V35(m,n):
    '''
    Test matrix 35: picture. Problem when m,n = 16384, 512
    '''
    img = imageio.imread('./data/testMatrices/imageCDMX.jpg')
    Af = np.array(img)
    l = Af.shape[0]
    A = np.zeros((3*l, Af.shape[1]))
    A[0:l, :] = Af[:, :, 0]
    A[l:2*l, :] = Af[:, :, 1]
    A[-l:, :] = Af[:, :, 2]
    V35, _, _ = svd( A[0:m, 0:n], full_matrices = False)
    V35 = V35[:, 0:n]
    return V35, "image"

def create_V36(m,n):
    '''
    Test matrix 36: 3Dspectralwave2 from suitesparse
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/3Dspectralwave2.mat")
    A = mat_suitsparse['Problem']
    A = np.real( A[0][0][2].toarray() )
    V36, _, _ = svd( A[0:m, 0:n], full_matrices = False ) # Get the submatrix of the dimensions we want
    V36 = V36[:, 0:n]
    return V36, "3Dspectralwave2"

def create_V37(m,n):
    '''
    Test matrix 37: cage13 from suitesparse
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/cage13.mat")
    A = mat_suitsparse['Problem']
    A = np.real( A[0][0][1].toarray() )
    V37, _, _ = svd( A[0:m, 0:n], full_matrices = False ) # Get the submatrix of the dimensions we want
    V37 = V37[:, 0:n]
    return V37, "cage13"

def create_V38(m,n):
    ''''
    Test matrix 38: nd6k from suitesparse
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/nd6k.mat")
    A = mat_suitsparse['Problem']
    A = A[0][0][0].toarray()
    V38, _, _ = svd(A[0:m, 0:n])
    V38 = V38[:, 2*n:3*n]
    return V38, "nd6k"
    
def create_V39(m,n):
    '''
    Test matrix 39: parts of DNVS/m_t1 in blocks
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/m_t1.mat")
    A = mat_suitsparse['Problem']
    A = A[0][0][2].toarray()
    sp = int(m/n)
    A39 = np.zeros((m,n))
    for i in range(sp):
        A39[i*n:(i+1)*n, :] = A[i*n:(i+1)*n, i*n:(i+1)*n]
    V39, _ = qr(A39, mode = 'reduced')
    return V39, "DNVS/m_t1"

def create_V40(m,n):
    '''
    Test matrix 40: left singular vectors from MNIST data set
    '''
    m = n # Because we need a square matrix
    A = createMNISTMatrix(m)
    V40, _, _  = svd(A)
    return V40

def create_A1(m, n):
    '''
    Just the MNIST data set. This is a square matrix
    '''
    m = min(m,n)
    A = createMNISTMatrix(m)
    return A, "MNIST full"

def create_A2(m, n, c = 8**10):
    '''
    Just the YearPredictionMSD data set. This is a square matrix
    '''
    m = min(m,n)
    A = createYPMSDMatrix(m, c)
    return A, "YPMSD full"

def create_A3(m, n):
    '''
    The YearPredictionMSD data set RAW, without the kernel transform
    '''
    n = min(n, 90)
    m = min(m, 2**18)
    A, _ = read_data_YPMSD("./data/YearPredictionMSD.txt", nrows = m, size = n)
    return A, "YPMSD raw"

def create_A4(m,n):
    '''
    The MNIST data set RAW, without the kernel transform
    '''
    n = min(n, 784)
    A, _ = read_data_MNIST(filename = "./data/mnist_780", nrows = m, size = n, save = False)
    return A, "MNIST raw"

def create_A6(m,n):
    '''
    Test matrix 6: Goodwin_071 RAw from suitesparse.
    Finite element discretization of the Navier-Stokes and similar
    transport equations on various geometries from Ralph Goodwin.
    '''
    mat_suitsparse = mat73.loadmat("./data/testMatrices/Goodwin_071.mat")
    A = mat_suitsparse['Problem']['A'].toarray()
    A = A[0:m, 0:n]
    return A, "Goodwin_071"

def create_A7(m,n, alpha = 0.8):
    '''
    Test matrix A7: U Sigma Vt, U and V are random
    orthogonal matrices. sigma_{1} = 1, \sigma_{i} = alpha^(i-1)
    '''
    break1 = 0
    break2 = break1 + n//3
    U = np.zeros((m,n), dtype = float)
    V = np.zeros((n,n), dtype = float)
    for i in range(n):
        indXU = np.random.randint(0, m, size = m//400)
        indXV = np.random.randint(0, n, size = n//200)
        U[indXU, i] = np.random.normal(scale = 10, size = (m//400,))
        V[indXV, i] = np.random.normal(scale = 20, size = (n//200,))
    U, _ = np.linalg.qr(U, mode = 'reduced')
    V, _ = np.linalg.qr(V, mode = 'reduced')
    sigma1 = [(-100/break1**2)*(i - break1)*(i + break1) for i in range(break1)]
    sigma2 = (break2 - break1)*[1]
    sigma3 = [alpha**(i/4) for i in range(0, n - break2)]
    sigma = np.array(sigma1 + sigma2 + sigma3)
    return U@np.diag(sigma)@V.T, "Exponential Distribution"

def create_A8(m,n, alpha = 0.80):
    '''
    Test matrix A8: U Sigma Vt, U and V are random
    orthogonal matrices. sigma_{1} = 1, \sigma_{i} = alpha^(i-1)
    '''
    break1 = n//6
    break2 = break1 + n//6
    break3 = break2 + n//6
    break4 = break3 + n//6
    break5 = break4 + n//6
    U = np.zeros((m,n), dtype = float)
    #V = np.zeros((n,n), dtype = float)
    for i in range(n):
        indXU = np.random.randint(0, m, size = m//400)
        indXV = np.random.randint(0, n, size = n//200)
        U[indXU, i] = np.random.normal(scale = 10, size = (m//400,))
        #V[indXV, i] = np.random.normal(scale = 20, size = (n//200,))
    U, _ = np.linalg.qr(U, mode = 'reduced')
    # Change the leverage scores
    weights = np.exp(np.linspace(-5, 10, m))
    weights[np.random.choice(range(m), size = m, replace = False)] = weights/norm(weights)
    U = (weights*U.T).T
    # V, _ = np.linalg.qr(V, mode = 'reduced')
    V = np.eye(n)
    sigma1 = break1*[2.0]
    sigma2 = [alpha**(i/4) for i in range(0, break1)]
    sigma3 = (break3 - break2)*[sigma2[-1]]
    sigma4 = [alpha**(i/4) for i in range(break1, break2)]
    sigma5 = (break5 - break4)*[sigma4[-1]]
    sigma6 = [alpha**(i/4) for i in range(break2, break3)]
    sigma = np.array(sigma1 + sigma2 + sigma3 + sigma4 + sigma5 + sigma6)
    return U@np.diag(sigma)@V.T, "Soft stairs"

def create_A10(m,n):
    '''
    Test matrix 10: f(x,y) = (sin(10*(y + x)))/(cos(100*(y - x)) + 1.1)
    '''
    x = np.arange(n)
    y = np.arange(m)
    A = np.zeros((m,n))
    for i in range(n):
        A[:, i] = ( np.sin(100*(y + x[i])) )/( np.cos(100*(y - x[i])) + 1.1 )
    return A, "f discretized"

def create_A11(m,n, a = 0.2, b = 2.0):
    '''
    Test matrix 11: from the sum square root tensor in Kressner STTA
    '''
    A = np.zeros((m,n))
    i2 = np.arange(m)
    fixm = (m - i2)/(m - 1)*a + (i2 - 1)/(m - 1)*b
    for i in range(n):
        A[:, i] = fixm + (n - i)/(n - 1)*a + (i - 1)/(n - 1)*b
    A = np.sqrt(A)
    return A, "sum sqrt"

