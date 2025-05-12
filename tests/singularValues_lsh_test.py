# /* 
# Comparing the singular values of U and \Psi_{k}*U, where 
# U is an mxn tall skinny orthonormal matrix and \Psi_{k} is:
#          \Psi_{0} = H[ D1  D2      Dp ]
#          \Psi_{1} = H[ R11*D1  R12*D2      R1p*Dp ]
#          \Psi_{2} = H[ G1*R11*D1  G2*R12*D2      Gp*R1p*Dp ]
#          \Psi_{3} = H[ R21*G1*R11*D1  R22*G2*R12*D2      R2p*Gp*R1p*Dp ]
# 
# */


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

import numpy as np
