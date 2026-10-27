# Creates the necessary test matrices. The prefix V indicates orthogonal
# testing matrices, the prefix A indicates non orthogonal testing matrices

import numpy as np
from numpy.linalg import svd, qr, norm
import scipy
from scipy import fft
from scipy.sparse import csc_matrix
from scipy import io
from scripts.gen_mnist import createMNISTMatrix
from scripts.gen_YPMSD import createYPMSDMatrix, read_data
from scripts.gen_YPMSD import read_data as read_data_YPMSD
from scripts.gen_mnist import read_data as read_data_MNIST
from math import sqrt, ceil, log
import h5py
import mat73
# import imageio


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
        if mode == 'orth':
            tests = [1,  2,  3,  4,  5,  6,  7,  8,  9, 10,
                    11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
                    31, 32, 33, 34, 35, 36, 37, 38, 39, 40]
        elif mode == 'suitesparse' or mode == 'ss':
            tests = [ 1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 
                     11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
                     21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
                     31, 32, 33, 34, 35, 36, 37, 38, 39, 40]
        else:
            tests = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                     11]
    if mode == "orth":
        pref = "V"
    elif mode == 'suitesparse' or mode == 'ss':
        pref = "S"
    else:
        pref = "A"
    listMat = []
    listDes = []
    if len(tests) == 1:
        # We only need to generate one matrix, don't output lists
        func_name = "create_" + pref + str(tests[0])
        V, dec = globals()[func_name](m,n)
        return V, dec, tests[0]
    for i in range(len(tests)):
        func_name = "create_" + pref + str(tests[i])
        V, dec = globals()[func_name](m,n)
        listMat += [V]
        listDes += [dec]
    return listMat, listDes, tests



def createTestMatrix(m = None, n = None, test = 1, mode = "orth", p = 0.5, r = 10):
    '''
    Function to create one test matrix with specified dimensions mxn (or default dimensions)
    If tests is set to all then all of the test matrices below are created. Otherwise
    tests should be a list of numbers for which the test matrices should be created. 
    Also returns a list with the description of the matrices created.
    IN:
         :param m, int: number of rows (optional)
         :param n, int: number of columns (optional)
         :param test int: number of the matrix that should be created
         :param mode string: if the test matrices should be orthogonal or not
    '''
    # if type(test == list):
    #     raise ValueError("Function used to create only one test matrix, use createTestMatrices instead")
    if mode == "orth":
        pref = "V"
    elif mode == 'suitesparse' or mode == 'ss':
        pref = "S"
    else:
        pref = "A"
        if test == 12 or test == 13 or test == 14 or test == 15:
            func_name = "create_" + pref + str(test)
            A, dec = globals()[func_name](m,n, p = p, r = r)
            return A, dec
    func_name = "create_" + pref + str(test)
    A, dec = globals()[func_name](m,n)
    return A, dec


def createRightHandSide(m = None, test = 1, n = None, A = None):
    '''
    Function to create one right hand side of size n x 1.
    IN:
         :param m, int: size
         :param test int: number of the matrix that should be created
         :param n, int: number of columns of A (needed for test 3)
         :param A, ndarray: matrix of the least squares problem (needed for test -1)
    OUT (tests -1 and 3): b, x_exact, res_opt = norm(A @ x_exact - b)
    '''
    # if type(test == list):
    #     raise ValueError("Function used to create only one test matrix, use createTestMatrices instead")
    if test == -1:
        return create_rhs_resOrth(A)
    if test == -2:
        return create_rhs_resOrth2(A)
    if test == 3 or test == 4:
        func_name = "create_b" + str(test)
        return globals()[func_name](m = m, n = n)
    pref = "b"
    func_name = "create_" + pref + str(test)
    A, dec = globals()[func_name](m)
    return A, dec


# Matrices starting with V are orthogonal matrices, matrices
# starting with A are not

def create_V0(m,n):
    '''
    Test matrix 0: n x n Identity and then block of zeros
    '''
    E1 = np.eye(n,n)
    V1 = np.zeros((m,n))
    V1[0:n, :] = E1
    V1 = np.ascontiguousarray(V1)
    return V1, "Block of identity matrix and zeros"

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
    V1 = np.ascontiguousarray(V1)
    return V1, "Rows of identity matrix scattered evenly"

def create_V2(m,n, seed = 123):
    '''
    Test matrix 2: left singular vectors of a Gaussian matrix.
    '''
    np.random.seed(seed)
    G = np.random.normal(size = (m,n))
    V2, _, _ = svd(G, full_matrices=False)
    V2 = np.ascontiguousarray(V2)
    return V2, "U from svd of a Gaussian matrix"

def create_V3(m,n):
    '''
    Test matrix 3: first columns of the mxm discret cosine transform 
    matrix (DCT)
    '''
    D = fft.dct(np.eye(m,n), axis = 0, norm='ortho')
    V3 = np.ascontiguousarray(D)
    return V3, "First columns of a DCT"

def create_V4(m,n):
    '''
    Test matrix 4: rows of the nxn DCT matrix scattered evenly across
    a zero matrix. There is a row of the DCT every m/n rows.
    '''
    ind = np.arange(0, m, int(m/n))
    E2 = fft.dct(np.eye(n), axis = 0, norm='ortho')
    V4 = np.zeros((m,n))
    V4[ind, :] = E2
    V4 = np.ascontiguousarray(V4)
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
    V6 = np.ascontiguousarray(V6)
    return V6, "Rows of nxn identity scattered at random"

def create_V7(m,n):
    '''
    Test matrix 7: blocks of the left singular vectors of the nxn MNIST
    data set concatenated. The blocks are scaled in such way that the leverage
    scores of the resulting matrix are increasing (no zero leverage scores)
    '''
    space = 2*int(log(m/n))
    k = np.arange(1, 2*space, 2, dtype=np.float64)
    weights = np.exp(k - k[-1])
    weights = np.sqrt(weights/np.sum(weights))
    A = createMNISTMatrix(n, 'mnist')
    V7 = np.zeros((m,n))
    for i in range(space):
        V7[i*n:(i+1)*n, :] = weights[i]*A
    V7, _, _ = svd(V7, full_matrices=False)
    V7 = np.ascontiguousarray(V7)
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
    space = 2*int(log(m/n))
    weights = np.exp(np.arange(1,2*space, 2))
    weights = np.sqrt(weights/np.sum(weights))
    V8 = np.zeros((m,n))
    for i in range(space):
        V8[i*n:(i+1)*n, :] = weights[i]*A
    np.random.seed(seed)
    ind = np.random.choice(np.arange(m), size = m, replace = False)
    V8[ind, :] = V8
    V8 = np.ascontiguousarray(V8)
    return V8, "Blocks of MNIST scattered at random"

def create_V9(m,n):
    '''
    Test matrix 9: the left singular vectors of the mxn Vandermonde 
    matrix built by using Legendre nodes.
    '''
    x, _ = np.polynomial.legendre.leggauss(m)
    Vand = np.vander(x, N = n)
    V9, _, _ = svd(Vand, full_matrices=False)
    V9 = np.ascontiguousarray(V9)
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
    V10 = np.ascontiguousarray(V10)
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
    V11 = np.ascontiguousarray(V11)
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
    V12 = np.ascontiguousarray(V12)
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
        AA = fft.dct(np.eye(2*n - 100), axis = 0, norm = 'ortho')
        BB = fft.dst(np.eye(2*n - 100), axis = 0, norm = 'ortho')
        A[0:(2*n - 100), :] = AA[:, 0:n]
        B[0:(2*n - 100), :] = BB[:, 0:n]
        V13[i*2*n:(i+1)*2*n, :] = 1/sqrt(2)*A
        V13[(i+1)*2*n:(i+2)*2*n, :] = 1/sqrt(2)*B
    V13 = 1/sqrt(sh/2)*V13
    V13 = np.ascontiguousarray(V13)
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
    V14 = np.copy(V14)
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
    A = np.copy(A)
    return A, "aligned right singular vectors, pairwise orthogonal right singular vectors"



# def create_V31(m,n):
#     '''
#     Test matrix 31: left singular matrix from k49_norm_10NN from suitesparse.
#     '''
#     mat_suitsparse = mat73.loadmat("./data/testMatrices/k49_norm_10NN.mat")
#     A = mat_suitsparse['Problem']['A'].toarray()
#     V31, _, _ = svd( A[0:m, 0:n], full_matrices = False  ) # Get the submatrix of the dimensions we want
#     V31 = V31[:, 0:n]
#     V31 = np.ascontiguousarray(V31)
#     return V31, "k49_norm_10NN"

# def create_V32(m,n):
#     '''
#     Test matrix 32: left singular matrix from Goodwin_071 from suitesparse.
#     Finite element discretization of the Navier-Stokes and similar
#     transport equations on various geometries from Ralph Goodwin.
#     '''
#     mat_suitsparse = mat73.loadmat("./data/testMatrices/Goodwin_071.mat")
#     A = mat_suitsparse['Problem']['A'].toarray()
#     V32, _, _ = svd(A[0:m, 0:n], full_matrices = False ) # Get the submatrix of the dimensions we want
#     V32 = V32[:, 0:n]
#     V32 = np.ascontiguousarray(V32)
#     return V32, "Goodwin_071"

# def create_V33(m,n):
#     '''
#     Test matrix 33: left singular matrix from windtunnel_evap3d from suitesparse.
#     '''
#     mat_suitsparse = mat73.loadmat("./data/testMatrices/windtunnel_evap3d.mat")
#     A = mat_suitsparse['Problem']['A'].toarray()
#     V33, _, _ = svd( A[0:m, 0:n], full_matrices = False ) # Get the submatrix of the dimensions we want
#     V33 = V33[:, 0:n]
#     V33 = np.ascontiguousarray(V33)
#     return V33, "windtunnel_evap3d"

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
    Max size: 2**16, 2**12
    '''
    A = np.loadtxt( './data/testMatrices/VG_mat1.csv', delimiter=",", dtype=complex)
    A = np.real(A)
    mA, nA = A.shape
    if( mA < m ):
        A = np.reshape( A, shape = (ceil(m/mA)*mA, -1) )
    V34, _, _ = svd( A[0:m, 0:n] ) # Get the submatrix of the dimensions we want
    V34 = V34[:, 0:n]
    V34 = np.ascontiguousarray(V34)
    return V34, "Vico-Greengard"

# def create_V35(m,n):
#     '''
#     Test matrix 35: picture. Problem when m,n = 16384, 512
#     '''
#     img = imageio.imread('./data/testMatrices/imageCDMX.jpg')
#     Af = np.array(img)
#     l = Af.shape[0]
#     A = np.zeros((3*l, Af.shape[1]))
#     A[0:l, :] = Af[:, :, 0]
#     A[l:2*l, :] = Af[:, :, 1]
#     A[-l:, :] = Af[:, :, 2]
#     V35, _, _ = svd( A[0:m, 0:n], full_matrices = False)
#     V35 = V35[:, 0:n]
#     V35 = np.ascontiguousarray(V35)
#     return V35, "image"

def create_V36(m,n):
    '''
    Test matrix 36: 3Dspectralwave2 from suitesparse
    '''
    filename = './data/testMatrices/3Dspectralwave2_raw.mat'
    with h5py.File(filename, 'r') as f:
        A_group = f['A']
        data = np.array(A_group['data'])
        data = np.array( [d[0] for d in data])
        ir = np.array(A_group['ir']).astype(np.int32)
        jc = np.array(A_group['jc']).astype(np.int32)
        A_sparse = csc_matrix((data, ir, jc), dtype = np.float64, shape=(292008, 292008))
        A = A_sparse[0:m, 0:n].toarray()
    V36, _, _ = svd( A, full_matrices = False ) # Get the submatrix of the dimensions we want
    V36 = V36[:, 0:n]
    V36 = np.ascontiguousarray(V36)
    return V36, "3Dspectralwave2"

def create_V37(m,n):
    '''
    Test matrix 37: cage13 from suitesparse
    '''
    filename = './data/testMatrices/cage13_raw.mat'
    with h5py.File(filename, 'r') as f:
        A_group = f['A']
        data = np.array(A_group['data'])
        ir = np.array(A_group['ir']).astype(np.int32)
        jc = np.array(A_group['jc']).astype(np.int32)
        A_sparse = csc_matrix((data, ir, jc), dtype = np.float64, shape=(445315, 445315))
        A = A_sparse[0:m, 0:n].toarray()
    V37, _, _ = svd( A, full_matrices = False ) # Get the submatrix of the dimensions we want
    V37 = V37[:, 0:n]
    V37 = np.ascontiguousarray(V37)
    return V37, "cage13"

def create_V38(m,n):
    ''''
    Test matrix 38: nd6k from suitesparse
    '''
    filename = "./data/testMatrices/nd6k_raw.mat"
    with h5py.File(filename, 'r') as f:
        A_group = f['A']
        data = np.array(A_group['data'])
        ir = np.array(A_group['ir']).astype(np.int32)
        jc = np.array(A_group['jc']).astype(np.int32)
        A_sparse = csc_matrix((data, ir, jc), dtype = np.float64, shape=(18000, 18000))
        A = A_sparse[0:min(m, 18000), 0:max(n, 18000)].toarray()
    A = A.reshape((ceil(m/18000)*18000, -1))
    V38, _, _ = svd(A[0:m, 0:n])
    V38 = V38[:, 2*n:3*n]
    V38 = np.ascontiguousarray(V38)
    return V38, "nd6k"
    
def create_V39(m,n):
    '''
    Test matrix 39: parts of DNVS/m_t1 in blocks
    '''
    filename = "./data/testMatrices/m_t1_raw.mat"
    with h5py.File(filename, 'r') as f:
        A_group = f['A']
        data = np.array(A_group['data'])
        ir = np.array(A_group['ir']).astype(np.int32)
        jc = np.array(A_group['jc']).astype(np.int32)
        A_sparse = csc_matrix((data, ir, jc), dtype = np.float64, shape=(97578, 97578))
        A = A_sparse[0:m, 0:n].toarray()
    V39, _ = qr(A, mode = 'reduced')
    V39 = np.ascontiguousarray(V39)
    return V39, "DNVS/m_t1"

def create_V40(m,n):
    '''
    Test matrix 40: left singular vectors from MNIST data set
    '''
    m = n # Because we need a square matrix
    A = createMNISTMatrix(m)
    V40, _, _  = svd(A)
    return V40, "Left singular vectors from MNIST"





def create_A1(m, n, c = 100):
    '''
    Just the MNIST data set. This is a square matrix
    '''
    m = min(m,n)
    A = createMNISTMatrix(m, c)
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

def create_A12(m,n, p = 1.2, r = 10):
    '''
    Diagonal matrix with polynomial decay
    '''
    A = np.zeros((m,n))
    diag = r*[1.0] # First r elements are 1
    diag += [ i**(-p) for i in range(r+1, n+1) ]
    np.fill_diagonal(A, diag)
    return A, "Polynomial decay diagonal matrix"


def create_A13(m,n, p = 1.8, r = 10):
    '''
    Diagonal matrix with exponential decay
    '''
    A = np.zeros((m,n))
    diag = r*[1.0] # First r elements are 1
    diag += [ 10**(-((i)*p)) for i in range(1, n - r + 1) ]
    np.fill_diagonal(A, diag)
    return A, "Exponential decay diagonal matrix"

def create_A14(m, n, p = 0.5, r = 250, procs = 64):
    '''
    Diagonal matrix with polynomial decay. The diagonal
    entries as scattered evenly for the amount of processors.
    '''
    A = np.zeros((m,n), dtype = np.float64)
    diag2 = r*[25.0] # First r elements are 1
    diag2 += [ 25.0*(i - r)**(-p) for i in range(r+1, n+1) ]
    diag = n*[0]
    for k in range(procs):
        subdiag = [diag2[i] for i in range(k, n, procs)]
        subdiag2 = []
        for i in range(procs):
            subdiag2 += [subdiag[j] for j in range(i, n//procs, procs)]
        diag[k*(m//procs):(k+1)*(m//procs) ] = subdiag2
    np.fill_diagonal(A, diag)
    return A, "Scattered polynomial decay diagonal matrix"

def create_A15(m, n, p = 1.2, r = 250, procs = 2):
    '''
    Diagonal matrix with exponential decay. The diagonal
    entries as scattered evenly for the amount of processors.
    '''
    A = np.zeros((m,n))
    diag2 = r*[1.0] # First r elements are 1
    diag2 += [ 10**(-((i)*p)) for i in range(1, n - r + 1) ]
    diag = n*[0]
    for k in range(procs):
        subdiag = [diag2[i] for i in range(k, n, procs)]
        subdiag2 = []
        for i in range(procs):
            subdiag2 += [subdiag[j] for j in range(i, n//procs, procs)]
        diag[k*(m//procs):(k+1)*(m//procs) ] = subdiag2
    np.fill_diagonal(A, diag)
    return A, "Scattered exponential decay diagonal matrix"

def create_A16(m, n, r, coherence_t = 0.5, seed = 166297, tail=1e-3, decay=0.9):
    '''
    Matrix with desired coherence and rank
    '''
    np.random.seed(seed)
    U, _ = qr(np.random.normal(size = (m,r)), 'reduced')
    E = np.zeros((n, r))
    E[np.arange(r), np.arange(r)] = 1.0     # coordinate sub.
    np.random.seed(seed + 1)
    R, _ = qr(np.random.normal(size = (n,r)))                        # random sub.
    V = (1 - coherence_t) * E + coherence_t * R
    Vr, _ = qr(V)                                                 # re-orthonormalise
    sigma = decay ** np.arange(r) * 10.0                          # signal spectrum
    A = (U * sigma[None, :]) @ (Vr[:, 0:r]).T
    np.random.seed(seed + 1)
    A = A + tail * np.random.normal(size = (m,n))                    # dense tail/noise
    # # recompute the *true* top-r right singular subspace of the realised A
    # _, _, Vt = svd(A, full_matrices=False)
    # Vr_true = Vt[:r, :].T
    return A, "Coherence controlled"

def create_A17(m, n, seed = 166297):
    '''
    Gaussian matrix with desired seed
    '''
    np.random.seed(seed)
    A = np.random.normal(size = (m,n))
    return A, "Gaussian matrix"


# The following matrices are from the Suitsparse collection

def create_S1(m = None, n = None):
    '''
    From the Suitesparse collection, Cohomology of various rings, from Matthias Franz, Univ. Konstanz, Germany
    16728 x 7176
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/Franz8.mat")
    A_ = mat_suitsparse['Problem']['A'][0][0].toarray()
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Franz8 from Suitsparse"


def create_S2(m = None, n = None):
    '''
    From the Suitesparse collection, Simplicial complexes from Homology from Volkmar Welker.
    17,325 x 6,930
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/mk11-b3.mat")
    A_ = mat_suitsparse['Problem'][0][0][2].toarray()
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Simplicial complexes from Suitsparse 1"


def create_S3(m = None, n = None):
    '''
    From the Suitespsrse collection, Simplicial complexes from Homology from Volkmar Welker.
    17,640 x 1,512
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    FINAL SIZE is m is non, n is none 8192
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/ch7-9-b2.mat")
    A_ = mat_suitsparse['Problem'][0][0][2].toarray()
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, 4*n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
        A[0:m, n_:2*n_] = A_[0:m, 0:n_]
        A[0:m, 2*n_:3*n_] = A_[0:m, 0:n_]
        A[0:m, 3*n_:4*n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Simplicial complexes from Suitsparse 2"


def create_S4(m = None, n = None):
    '''
    From the Suitesparse collection, Cohomology of various rings, from Matthias Franz, Univ. Konstanz, Germany
    19,588 x 4,164
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/Franz9.mat")
    A_ = mat_suitsparse['Problem'][0][0][2].toarray()
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Cohomology of various rings, from Matthias Franz, Univ. Konstanz, Germany"


def create_S5(m = None, n = None):
    '''
    From the Suitesparse collection, Rank deficient least squares problem, D. Maragal, NY Power Authority
    21,255 x 10,152
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/Maragal_6.mat")
    A_ = mat_suitsparse['Problem'][0][0][2].toarray()
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Rank deficient least squares problem, D. Maragal, NY Power Authority"


def create_S6(m = None, n = None):
    '''
    From the Suitesparse collection, Power system state simulation matrix, Yunzhi Cheng, UT Arlington
    26722 x 11028
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/psse0.mat")
    A_ = mat_suitsparse['Problem'][0][0][2].toarray()
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Power system state simulation matrix, Yunzhi Cheng, UT Arlington"


def create_S7(m = None, n = None):
    '''
    From the Suitesparse collection, Computer vision problem. Ira Kemelmacher, Weizmann Inst., Israel
    26722 x 11028
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/Kemelmacher.mat")
    A_ = mat_suitsparse['Problem'][0][0][2].toarray()
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Computer vision problem. Ira Kemelmacher, Weizmann Inst., Israel"


def create_S8(m = None, n = None):
    '''
    From the Suitesparse collection, Power system state simulation matrix, Yunzhi Cheng, UT Arlington
    28,634 x 11,028
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/psse2.mat")
    A_ = mat_suitsparse['Problem'][0][0][2].toarray()
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Power system state simulation matrix, Yunzhi Cheng, UT Arlington"


def create_S9(m = None, n = None):
    '''
    From the Suitesparse collection, Bob Sumner, MIT. a computer graphics problem
    29493 x 11822
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/graphics.mat")
    A_ = mat_suitsparse['Problem'][0][0][2].toarray()
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Bob Sumner, MIT. a computer graphics problem"


def create_S10(m = None, n = None):
    '''
    From the Suitesparse collection, Rank deficient least squares problem, D. Maragal, NY Power Authority
    46845 x 26564
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/Maragal_7.mat")
    A_ = mat_suitsparse['Problem'][0][0][2].toarray()
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Rank deficient least squares problem, D. Maragal, NY Power Authority"


def create_S11(m = None, n = None):
    '''
    From the Suitesparse collection, Cohomology of various rings, from Matthias Franz, Univ. Konstanz, Germany
    47,104 x 30,144
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/Franz11.mat")
    A_ = mat_suitsparse['Problem'][0][0][2].toarray()
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Cohomology of various rings, from Matthias Franz, Univ. Konstanz, Germany"


def create_S12(m = None, n = None):
    '''
    From the Suitesparse collection, Differentials of the Voronoi complex of perfect forms of rank 7 mod GL_7(Z)
    47271 x 8899
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/GL7d13.mat")
    A_ = mat_suitsparse['Problem'][0][0][2].toarray()
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Differentials of the Voronoi complex of perfect forms of rank 7 mod GL_7(Z)"


def create_S13(m = None, n = None):
    '''
    From the Suitesparse collection, Simplicial complexes from Homology from Volkmar Welker.
    51813 x 20058
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/n4c6-b5.mat")
    A_ = mat_suitsparse['Problem'][0][0][2].toarray()
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Simplicial complexes from Homology from Volkmar Welker."


def create_S14(m = None, n = None):
    '''
    From the Suitesparse collection, Simplicial complexes from Homology from Volkmar Welker.
    51975 x 13860
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/mk12-b3.mat")
    A_ = mat_suitsparse['Problem'][0][0][2].toarray()
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Simplicial complexes from Homology from Volkmar Welker."


def create_S15(m = None, n = None):
    '''
    From the Suitesparse collection, high fillin with exact partial pivoting
    68600 x 21961
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/deltaX.mat")
    A_ = mat_suitsparse['Problem'][0][0][2].toarray()
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "high fillin with exact partial pivoting"


def create_S16(m = None, n = None):
    '''
    From the Suitesparse collection, Matrix from Victor Pereyra, Stanford University
    71952 x 2704
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/landmark.mat")
    A_ = mat_suitsparse['Problem'][0][0][0].toarray()
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Matrix from Victor Pereyra, Stanford University"


def create_S17(m = None, n = None):
    '''
    From the Suitesparse collection, Tomographic reconstruction of a particle field in fluid flow, T. Clark
    73159 x 59498
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/tomographic1.mat")
    A_ = mat_suitsparse['Problem'][0][0][2].toarray()
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Tomographic reconstruction of a particle field in fluid flow, T. Clark"


def create_S18(m = None, n = None):
    '''
    From the Suitesparse collection, Earth's crust underneath Japan, Harvard Seismology Group
    73159 x 59498
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/JP.mat")
    A_ = mat_suitsparse['Problem'][0][0][2].toarray()
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Earth's crust underneath Japan, Harvard Seismology Group"


def create_S19(m = None, n = None):
    '''
    From the Suitesparse collection, Simplicial complexes from Homology from Volkmar Welker.
    104115 x 51813
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/n4c6-b6.mat")
    A_ = mat_suitsparse['Problem'][0][0][2].toarray()
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Simplicial complexes from Homology from Volkmar Welker."


def create_S20(m = None, n = None):
    '''
    From the Suitesparse collection, Netlib LP problem pds_10: minimize c'*x, where Ax=b, lo<=x<=hi
    49932 x 16558
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/lp_pds_10.mat")
    A_ = mat_suitsparse['Problem'][0][0][2].toarray().T
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Netlib LP problem pds_10: minimize c'*x, where Ax=b, lo<=x<=hi"


def create_S21(m = None, n = None):
    '''
    From the Suitesparse collection, Netlib LP problem stocfor3: minimize c'*x, where Ax=b, lo<=x<=hi
    16675 x 23541
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/lp_stocfor3.mat")
    A_ = mat_suitsparse['Problem'][0][0][2].toarray().T
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Netlib LP problem stocfor3: minimize c'*x, where Ax=b, lo<=x<=hi"


def create_S22(m = None, n = None):
    '''
    From the Suitesparse collection, linear programming problem, C. Meszaros test set
    31223 x 17613
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/testbig.mat")
    A_ = mat_suitsparse['Problem'][0][0][7].toarray().T
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "linear programming problem, C. Meszaros test set"


def create_S23(m = None, n = None):
    '''
    From the Suitesparse collection, linear programming problem, C. Meszaros test set
    36321 x 18425
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/south31.mat")
    A_ = mat_suitsparse['Problem'][0][0][7].toarray().T
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "linear programming problem, C. Meszaros test set"


def create_S24(m = None, n = None):
    '''
    From the Suitesparse collection, linear programming problem, C. Meszaros test set
    45877 x 18906
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/dbir2.mat")
    A_ = mat_suitsparse['Problem'][0][0][7].toarray().T
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "linear programming problem, C. Meszaros test set"


def create_S25(m = None, n = None):
    '''
    From the Suitesparse collection, Combinatorial optimization as polynomial eqns, Susan Margulies, UC Davis
    44448 x 19020
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/cat_ears_4_4.mat")
    A_ = mat_suitsparse['Problem'][0][0][2].toarray().T
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Combinatorial optimization as polynomial eqns, Susan Margulies, UC Davis"


def create_S26(m = None, n = None):
    '''
    From the Suitesparse collection, LP lower bounds for quadratic assignment problems
    29856 x 19728
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/nug08-3rd.mat")
    A_ = mat_suitsparse['Problem'][0][0][7].toarray().T
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "LP lower bounds for quadratic assignment problems"


def create_S27(m = None, n = None):
    '''
    From the Suitesparse collection, linear programming problem, C. Meszaros test set
    43019 x 20894
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/route.mat")
    A_ = mat_suitsparse['Problem'][0][0][7].toarray().T
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "linear programming problem, C. Meszaros test set"


def create_S28(m = None, n = None):
    '''
    From the Suitesparse collection, linear programming problem, C. Meszaros test set
    47235 x 22002
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/ts-palko.mat")
    A_ = mat_suitsparse['Problem'][0][0][7].toarray().T
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "linear programming problem, C. Meszaros test set"


def create_S29(m = None, n = None):
    '''
    From the Suitesparse collection, Deterministic equiv. of stochastic linear programming problem
    47185 x 22400
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/fxm4_6.mat")
    A_ = mat_suitsparse['Problem'][0][0][7].toarray().T
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Deterministic equiv. of stochastic linear programming problem"


def create_S30(m = None, n = None):
    '''
    From the Suitesparse collection, Linear programming problem (H. Mittelmann test set)
    48920 x 24284
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/fome12.mat")
    A_ = mat_suitsparse['Problem'][0][0][7].toarray().T
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Linear programming problem (H. Mittelmann test set)"


def create_S31(m = None, n = None):
    '''
    From the Suitesparse collection, Simplicial complexes from Homology from Volkmar Welker.
    69235 x 25605
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/n4c6-b12.mat")
    A_ = mat_suitsparse['Problem'][0][0][2].toarray().T
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Simplicial complexes from Homology from Volkmar Welker."


def create_S32(m = None, n = None):
    '''
    From the Suitesparse collection, LP sequence: pltexpa2-6, 2-16, 3_6, 3_16, 4_6
    70364 x 26894
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/pltexpa.mat")
    A_ = mat_suitsparse['Problem'][0][0][7].toarray().T
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "LP sequence: pltexpa2-6, 2-16, 3_6, 3_16, 4_6"


def create_S33(m = None, n = None):
    '''
    From the Suitesparse collection, Combinatorial optimization as polynomial eqns, Susan Margulies, UC Davis
    67593 x 27693
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/flower_7_4.mat")
    A_ = mat_suitsparse['Problem'][0][0][2].toarray().T
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Combinatorial optimization as polynomial eqns, Susan Margulies, UC Davis"


def create_S34(m = None, n = None):
    '''
    From the Suitesparse collection, Netlib LP problem ken_13: minimize c'*x, where Ax=b, lo<=x<=hi
    42659 x 28632
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/lp_ken_13.mat")
    A_ = mat_suitsparse['Problem'][0][0][2].toarray().T
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Netlib LP problem ken_13: minimize c'*x, where Ax=b, lo<=x<=hi"


def create_S35(m = None, n = None):
    '''
    From the Suitesparse collection, LP sequence: sctap1-2r-4, 8, 8b, 27, 32, 54, 64, 108, 216, 480
    63426 x 28830
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/sctap1-2r.mat")
    A_ = mat_suitsparse['Problem'][0][0][7].toarray().T
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "LP sequence: sctap1-2r-4, 8, 8b, 27, 32, 54, 64, 108, 216, 480"


def create_S36(m = None, n = None):
    '''
    From the Suitesparse collection, Rank deficient problem, D. Maragal, NY Power Authority
    75077 x 33212
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/Maragal_8.mat")
    A_ = mat_suitsparse['Problem'][0][0][2].toarray().T
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Rank deficient problem, D. Maragal, NY Power Authority"


def create_S37(m = None, n = None):
    '''
    From the Suitesparse collection, Linear programming problem (H. Mittelmann test set)
    108175 x 33874
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/fome20.mat")
    A_ = mat_suitsparse['Problem'][0][0][7].toarray().T
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Linear programming problem (H. Mittelmann test set)"


def create_S38(m = None, n = None):
    '''
    From the Suitesparse collection, linear programming problem, C. Meszaros test set
    67147 x 34506
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/world.mat")
    A_ = mat_suitsparse['Problem'][0][0][7].toarray().T
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "linear programming problem, C. Meszaros test set"


def create_S39(m = None, n = None):
    '''
    From the Suitesparse collection, Simplicial complexes from Homology from Volkmar Welker.
    52920 x 35280
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/ch7-7-b5.mat")
    A_ = mat_suitsparse['Problem'][0][0][2].toarray().T
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Simplicial complexes from Homology from Volkmar Welker."


def create_S40(m = None, n = None):
    '''
    From the Suitesparse collection, Linear programming problem (H. Mittelmann test set)
    97840 x 48568
    If m and n are None returns the matrix padded with zeros (or cropped)
    to the closest power of 2.
    '''
    mat_suitsparse = scipy.io.loadmat("./data/testMatrices/fome13.mat")
    A_ = mat_suitsparse['Problem'][0][0][7].toarray().T
    if m is None and n is None:
        n = 2**round(log(A_.shape[1], 2))
        m = ( A_.shape[0] // 16 ) * 16
        n_ = min(n, A_.shape[1])
        A = np.zeros((m, n), dtype=A_.dtype)
        A[0:m, 0:n_] = A_[0:m, 0:n_]
    elif n is None:
        m = min(m, A_.shape[0])
        A = A_[0:m, :]
    else:
        n = min(n, A_.shape[1])
        A = A_[:, 0:n]
    return A, "Linear programming problem (H. Mittelmann test set)"


## Right hand sides

def create_b0(m, n = None, seed = 166297):
    '''
    Right hand side vector b = [x* e]'
    with e Gaussian normal
    '''
    if n is None:
        n = m // 2
    b = np.ones((m, 1))
    np.random.seed(seed)
    b[n:] = np.random.normal(size = (m - n, 1))
    return b, "Block of ones, block of Gaussian"


def create_b1(m, seed = 166297, nnz = 10):
    '''
    Ones at random locations
    '''
    b = np.zeros((m, 1))
    np.random.seed(seed)
    ind = np.random.choice(np.arange(m), size = nnz, replace = False)
    b[ind] = 1
    return b, "Ones at random locations"

def create_b2(m, seed = 166297):
    '''
    Gaussian vector
    '''
    np.random.seed(seed)
    b = np.random.normal(size = (m, 1))
    return b, "Gaussian vector"

def create_b3(m, n):
    '''
    The 6th canonical vector e_6. Row 5 of the V14-family matrices
    (e.g. V15) is zero when m//n >= 6 and rep <= 5, so b is orthogonal
    to range(A) and x_exact = 0 is the least squares solution.
    '''
    b = np.zeros((m, 1))
    b[5] = 1
    # x_exact = 0, so the optimal residual is b itself
    return b, np.zeros((n, 1)), norm(b)

def create_b4(m, n):
    '''
    Las canonical vector e_m
    '''
    b = np.zeros((m, 1))
    b[-1] = 1
    return b, np.zeros((n, 1)), norm(b)


######### Create right hand sides with orthogonal residual

def create_rhs_resOrth(A, seed = 166297):
    '''
    Create a right hand side vector b such that the residual 
    r = b - Ax is orthogonal to the columns of A. Only works
    for tall and skinny matrices.
    '''
    rng = np.random.default_rng(seed)
    m, n = A.shape
    x = rng.standard_normal((n, 1))   # nonzero x*, the key change
    r = np.zeros((m, 1))
    r[6] = 1.0*1e-6  # spiky residual e_6
    b = A @ x + r
    return b, x, 1e-6

def create_rhs_resOrth2(A, seed = 166297):
    '''
    Create a right hand side vector b such that the residual 
    r = b - Ax is orthogonal to the columns of A. Only works
    for tall and skinny matrices.
    '''
    rng = np.random.default_rng(seed)
    m, n = A.shape
    x = rng.standard_normal((n, 1))   # nonzero x*, the key change
    r = np.zeros((m, 1))
    r[-1] = 1.0*1e-6  # spiky residual e_6
    b = A @ x + r
    return b, x, 1e-6