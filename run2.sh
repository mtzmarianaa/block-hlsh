#!/bin/bash
#SBATCH --qos=math-454
#SBATCH --account=math-454
#SBATCH --nodes 1
#SBATCH --ntasks 64
#SBATCH --cpus-per-task 1
#SBATCH --time=30:00:00

module purge
module load gcc openmpi python py-mpi4py py-h5py py-scipy py-pandas py-matplotlib

# srun python tests/singularValues_lsh_test.py

# srun python tests/levScGaps_rotLevs_lsh_test.py

# srun python tests/sketchTimes_lsh_test.py

srun python tests/nystrom_test2.py