# We plot the empirical injectivity and dilation of various random sketching matrices
# Given an orthogonal matrix V \in \R^{m \times n} we compute its sketch \Omega V
# then we get the sketched matrix's lowest and highest singular values. For different
# values of n we plot these values. We plot the run time of sketching these tall and
# skinny matrices: for different values of n we plot the sketching run time. We plot the
# leverage scores of the different matrices before sketching and after sketching
# for each different value of n. The sketching size is set to 1.5*n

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
pathPlots += "Documents-MarianasMacBookPro/EPFL/Block HRHT/Figures/error_ratio/"

import numpy as np
import matplotlib.pyplot as plt
import json
from src.block_hlsh.utils import wesAndersonColors