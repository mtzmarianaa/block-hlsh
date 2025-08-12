# Generates custom sized matrix from MNIST data set

import numpy as np
import pandas as pd
from pathlib import Path


# The following files are related to the MNIST data set. Note that
# when the user first downloads the data set, not all of these files
# exists, some of them have to be created using the functions below

'''
"./data/mnist_780"          Contains some raws of the raw MNIST data set (n x (size + 1))
"./data/denseDataMNIST.csv"      Formated MNIST data set, no RBF transformation (n x size)
"./data/labelsMNIST.csv"         Labels of the MNIST data set (n x 1)
"./data/A_mnist.csv"              SPD from the RBF transformation applied to the MNIST data set (n x n)

'''

def read_data(filename, nrows = None, size=784, save=False):
    '''
    Read MNIST sparse data from filename and transforms this into a dense
    matrix, each line representing an entry of the database (i.e. a "flattened"
    image). 

    :param filename: file containing rows of the MNIST data set RAW
    :param nrows: number of rows from the data set to consider
    :param size: number of columns from the data set to consider
    :param save: true or false, weather to save the transformation to disc or not

    '''
    print("Starting to format data")
    if nrows is None:
        dataR = pd.read_csv(filename, sep=',', header=None)
        n = len(dataR)
    else:
        dataR = pd.read_csv(filename, sep=',', header=None, nrows = nrows)
        n = len(dataR)
    data = np.zeros((n, size))
    labels = np.zeros((n, 1))
    # Format accordingly
    for i in range(n):
        l = dataR.iloc[i, 0]
        # We know that the first digit is the label
        labels[i] = int(l[0])
        l = l[2:]
        indices_values = [tuple(map(float, pair.split(':')))
                          for pair in l.split()]
        # Separate indices and values
        indices, values = zip(*indices_values)
        indices = [int(i) for i in indices]
        # Fill in the values at the specified indices
        data[i, indices] = values
    if save:
        np.savetxt('./data/denseDataMNIST.csv', data, delimiter=',', fmt='%10.f')
        np.savetxt('./data/labelsMNIST.csv', data, delimiter=',', fmt='%10.f')
    return data, labels

def create_rbf_kernel_matrix(data, num_samples, c=100):
    X = data[:num_samples, :]
    gamma = 1/(c**2)
    X_norm = np.sum(X ** 2, axis = -1)
    K = np.exp(-gamma * (X_norm[:,None] + X_norm[None,:] - 2 * np.dot(X, X.T)))
    return K.astype(np.float32)

## optimzied version that uses numexpr
def create_rbf_kernel_matrix_opt(data, num_samples, c=100):
    import numexpr as ne
    from scipy.linalg.blas import sgemm, dgemm
    X = data[:num_samples, :]
    gamma = 1/(c**2)
    X_norm = -gamma*np.einsum('ij,ij->i',X,X)
    res =  ne.evaluate('exp(A + B + C)', {\
        'A' : X_norm[:,None],\
        'B' : X_norm[None,:],\
        'C' : sgemm(alpha=2.0*gamma, a=X, b=X, trans_b=True),\
        'g' : gamma
    })
    return res.astype(np.float32)

def build_A(filename = None, data = None, c=10**4, save = False):
    '''
    Function to build A out of a data base using the RBF exp( -|| x i - x j || /
    c). The function solely based on NumPy broadcasting and is therefore
    superior to methods involving Python loops. If filename is given then
    we read the formated yet not transformed MNIST data from this file. If data
    is given then this is the (n x size) formated MNIST data set.

    :param filename: string containing the path to the formated MNIST data set
    :param data: numpy array with the formatted MNIST data set
    :param c: parameter for the RBF transformation
    :param save: true or false, weather to save the transformation to disc or not

    '''
    if( filename is None and data is None ):
        raise ValueError("File name or data need to be provided")
    if( data is None ):
        print("Starting to read formatted data from disc")
        data = pd.read_csv(filename, delimiter=",", dtype=float).values
    print("Data size: ", data.shape)
    try:
        # With numex
        A = create_rbf_kernel_matrix_opt(data, data.shape[0], c = c)
    except:
        A = create_rbf_kernel_matrix(data, data.shape[0], c = c)
    if save:
        A.tofile('./data/A_mnist.csv', sep=',', format='%10.f')
    return A


def createMNISTMatrix(n, c = 100):
    '''
    Creates the test matrix and labels from the MNIST data set. Depending on
    what has been saved to disc we build the test matrix.

    :param n: Number of rows from the MNIST data set to consider
    :param c: parameter for the RBF transformation
    :param save: true or false, weather to save the transformation to disc or not
    '''
    if type(n)==str:
        n = 2**13
    if type(c)==str:
        c=100
    matrixFile = Path("./data/A_mnist.csv")
    dataFile = Path("./data/denseDataMNIST.csv")
    if matrixFile.is_file():
        print("Matrix pre saved, just reading it")
        V = pd.read_csv("./data/A_mnist.csv", delimiter=",", dtype=float).values
        labels = pd.read_csv('./data/labelsMNIST.csv', delimiter=",", dtype=float).values
        print("Matrix read")
    elif dataFile.is_file():
        print("Data formated, building matrix")
        labels = pd.read_csv('./data/labelsMNIST.csv', delimiter=",", dtype=float).values
        V = build_A(filename = "./data/denseDataMNIST.csv", c = c, save = False)
    else:
        print("Data unprocessed, formatting and building")
        data, labels = read_data(filename = "./data/mnist_780", nrows = n, save = False)
        V = build_A( data = data, c = c, save = False )
    return V
    