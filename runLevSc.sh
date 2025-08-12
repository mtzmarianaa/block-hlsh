#!/bin/bash
#SBATCH --qos=math-454
#SBATCH --account=math-454
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 1
#SBATCH --time=5:30:00

module purge
module load gcc openmpi python py-mpi4py

srun python tests/levScGaps_rotLevs_lsh_test.py

# python tests/levScGaps_lsh_plot.py