# Generates custom sized matrix from YearPredictionMSD (YPMSD) data set

import numpy as np
import pandas as pd
from pathlib import Path


# The following files are related to the YPMSD data set. Note that
# when the user first downloads the data set, not all of these files
# exists, some of them have to be created using the functions below

'''
"./data/YearPredictionMSD.txt"   Contains some raws of the raw YPMSD data set (n x (size + 1))
"./data/denseDataYPMSD.csv"      Formated YPMSD data set, no RBF transformation (n x size)
"./data/labelsYPMSD.csv"         Labels of the YPMSD data set (n x 1)
"./data/A_YPMSD.csv"             SPD from the RBF transformation applied to the YPMSD data set (n x n)

'''

def read_data(filename, nrows = None, size=None, save=False):
    '''
    Read YPMSD sparse data from filename and transforms this into a dense
    matrix, each line representing an entry of the database (i.e. a "flattened"
    image). 

    :param filename: file containing rows of the YPMSD data set RAW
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
    if size is None:
        size = dataR.shape[1] - 1
    data = np.zeros((n, size))
    labels = np.zeros((n, 1))
    # Format accordingly
    labels = np.array(dataR.iloc[:, 0])
    data = np.array(dataR.iloc[:, 1:size])
    if save:
        np.savetxt('./data/denseDataYPMSD.csv', data, delimiter=',', fmt='%10.f')
        np.savetxt('./data/labelsYPMSD.csv', data, delimiter=',', fmt='%10.f')
    return data, labels


def build_A(filename = None, data = None, c=5**10, save = False):
    '''
    Function to build A out of a data base using the RBF exp( -|| x i - x j || /
    c). The function solely based on NumPy broadcasting and is therefore
    superior to methods involving Python loops. If filename is given then
    we read the formated yet not transformed YPMSD data from this file. If data
    is given then this is the (n x size) formated YPMSD data set.

    :param filename: string containing the path to the formated YPMSD data set
    :param data: numpy array with the formatted YPMSD data set
    :param c: parameter for the RBF transformation
    :param save: true or false, weather to save the transformation to disc or not

    '''
    assert( filename is not None or data is not None)
    if( data is None ):
        print("Starting to read formatted data from disc")
        data = pd.read_csv(filename, delimiter=",", dtype=float).values
    print("Data size: ", data.shape)
    data_norm = np.sum(data ** 2, axis=-1)
    A = np.exp(-(1/c) * (data_norm[:, None] +
               data_norm[None, :] - 2 * np.dot(data, data.T)) )
    if save:
        A.tofile('./data/A_YPMSD.csv', sep=',', format='%10.f')
    return A


def createYPMSDMatrix(n, c = 5**10):
    '''
    Creates the test matrix and labels from the YPMSD data set. Depending on
    what has been saved to disc we build the test matrix.

    :param n: Number of rows from the YPMSD data set to consider
    :param c: parameter for the RBF transformation
    :param save: true or false, weather to save the transformation to disc or not
    '''
    if type(n)==str:
        n = 2**13
    if type(c)==str:
        c=5**10
    matrixFile = Path("./data/A_YPMSD.csv")
    dataFile = Path("./data/denseDataYPMSD.csv")
    if matrixFile.is_file():
        print("Matrix pre saved, just reading it")
        V = pd.read_csv("./data/A_YPMSD.csv", delimiter=",", dtype=float).values
        print("Matrix read")
    elif dataFile.is_file():
        print("Data formated, building matrix")
        V = build_A(filename = "./data/denseDataYPMSD.csv", c = c, save = False)
    else:
        print("Data unprocessed, formatting and building")
        data, _ = read_data(filename = "./data/YearPredictionMSD.txt", nrows = n, save = False)
        V = build_A( data = data, c = c, save = False )
    return V