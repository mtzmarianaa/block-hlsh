# We use different matrices to test the block HLSH, Gaussian, and sparse sketching matrices.
# We compute the mean error ratio and sample variance error ratio of these
# low rank approximations in contrast with the SVD low rank approximation

#### PLOTTING SCRIPT


import os
import sys
PROJECT_PATH = os.getcwd()
SOURCE_PATH = os.path.join(
    PROJECT_PATH,"src/block_hlsh"
)
SCRIPTS_PATH = os.path.join(
    PROJECT_PATH,"scripts/"
)

sys.path.append(PROJECT_PATH)
sys.path.append(SOURCE_PATH)
sys.path.append(SCRIPTS_PATH)
pathPlots = "/Users/mmartine/Library/Mobile Documents/com~apple~CloudDocs/Documents/"
pathPlots += "Documents - Mariana’s MacBook Pro/EPFL/Block HRHT/Figures/error_ratio/"

import numpy as np
import matplotlib.pyplot as plt
import json
from src.block_hlsh.utils import wesAndersonColors

cWA = wesAndersonColors()
fName = "error_ratio_l8_1d_loc" # sketching size, which sketch, local or not
fNameT = "time_l8_1d_loc" # sketching size, which sketch, local or not


# Read data error ratios
filePathIn = "./data/ErrorRatio/" + fName + ".json"
with open(filePathIn, 'r') as f:
    data = json.load(f)
f.close()
# Read data timings
filePathIn = "./data/ErrorRatio/" + fNameT + ".json"
with open(filePathIn, 'r') as f:
    dataT = json.load(f)
f.close()
