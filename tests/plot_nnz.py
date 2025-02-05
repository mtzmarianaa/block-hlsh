# Testing matrices with the Nystrom method. For each changing parameter
# we measure the following:
#    - time taken to perform the Nystrom approximation
#    - Relative Frobenius error
#    - Condition number of the Nystrom approximation

import os
import sys
PROJECT_PATH = os.getcwd()
SOURCE_PATH = os.path.join(
    PROJECT_PATH,"src/block_hlsh"
)
SCRIPTS_PATH = os.path.join(
    PROJECT_PATH,"scripts/"
)

sys.path.append(SOURCE_PATH)
sys.path.append(SCRIPTS_PATH)

import numpy as np
import matplotlib.pyplot as plt
from src.block_hlsh.utils import colorFader3
import pickle
import json
import pandas as pd

plt.ion()

matrixName = os.environ["BSRHT_MATRIX_FILE"]
ss = json.loads(os.environ["SS"])
ranks = json.loads(os.environ["RANKS"])
nexp = json.loads(os.environ["NEXP"])
l = json.loads(os.environ["L"])
n = json.loads(os.environ["N"])
nRanks = len(ranks)
lenSS = len(ss)

# Import everything from the pickled objects
file = open("./results_mnist_s.pkl", "rb")
results_s = pickle.load(file)
file.close()
times, nyErr_s, svdErr_s = results_s
ranks = np.array(ranks)

# We need to process the data if we want to plot error bars
metaD0 = np.empty((lenSS, nexp, nRanks))
metaD1 = np.empty((lenSS, nexp, nRanks))
for j in range(nRanks):
    for w in range(nexp):
        for i in range(lenSS):
            metaD0[i,w,j] = ranks[j]
            metaD1[i,w,j] = ss[i]
data_err = np.empty((lenSS*nexp*nRanks, 3))
data_err[:, -1] = np.reshape(nyErr_s, lenSS*nexp*nRanks)
data_err[:, 0] = np.reshape(metaD0, lenSS*nexp*nRanks)
data_err[:, 1] = np.reshape(metaD1, lenSS*nexp*nRanks)
df_err = pd.DataFrame(data = data_err, columns = ['ranks', 's', 'error'])

# Separate according to s
s1_df = df_err[ df_err["s"] == 1 ]
s2_df = df_err[ df_err["s"] == 2 ]
s3_df = df_err[ df_err["s"] == 3 ]
s4_df = df_err[ df_err["s"] == 4 ]
s5_df = df_err[ df_err["s"] == 5 ]
s6_df = df_err[ df_err["s"] == 6 ]
s7_df = df_err[ df_err["s"] == 7 ]
s8_df = df_err[ df_err["s"] == 8 ]
s9_df = df_err[ df_err["s"] == 9 ]
s10_df = df_err[ df_err["s"] == 10 ]
s250_df = df_err[ df_err["s"] == 250 ]

plots_ss = df_err["ranks"].unique()
plot_positions = np.linspace(-1,1,7)*.3
colors_s = colorFader3(c1= "#ff8700", c2 = "#b200ff", c3 = "#00a2ff", nCol = lenSS)

fig, (ax0, ax1) = plt.subplots(1, 2)
ax0.loglog(ranks, svdErr_s, c="black", label = "exact svd", linewidth = 0.9)

for i, df in enumerate([s1_df, s2_df, s3_df, s4_df, s5_df, s6_df, 
                        s7_df, s8_df, s9_df, s10_df, s250_df]):
    df_ranks = df.groupby("ranks")
    error_gb = df_ranks.error
    errors05 = error_gb.quantile(0.5).values
    errors08 = error_gb.quantile(0.9).values - errors05
    errors02 = errors05 - error_gb.quantile(0.1).values
    var = df_ranks.var()["error"].values

    ax0.errorbar(
        plots_ss,
        errors05,
        yerr=np.stack([errors02, errors08]),
        label= "s = " + str(ss[i]),
        capsize=3,
        linestyle="",
        color = colors_s[i],
        alpha = 0.7
    )

    ax1.loglog(ranks, 
               var, 
               c = colors_s[i], 
               label = "s = " + str(ss[i]),
               linewidth = 0.9,
               alpha = 0.8)

plt.suptitle("Nystrom approximation with c-block HRHT p = 4, l = " + str(l) + " n = " + str(n))
ax0.set_title("Relative Frobenius error")
ax0.set_xlabel("Approximation rank")
ax0.set_ylabel("Relative Frobenius error")
ax0.set_xlim([ranks[0], ranks[-1]])
ax0.legend()
ax1.set_title("Sample variance relative Frobenius error")
ax1.set_xlabel("Approximation rank")
ax1.set_ylabel("Sample variance")
ax1.set_xlim([ranks[0], ranks[-1]])
ax1.legend()
plt.rcParams['figure.figsize'] = [18, 6]
plt.savefig("/Users/mmartine/Library/Mobile Documents/com~apple~CloudDocs/Documents/Documents - Mariana’s MacBook Pro/EPFL/Block HRHT/Figures/ExperimentsClusterMPI/Sketch_frobErr_mnist_changeS.png")