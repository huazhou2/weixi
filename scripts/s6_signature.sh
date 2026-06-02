#!/bin/bash
#SBATCH --partition=cpu_short
#SBATCH --nodes=1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=1
#SBATCH --time=0-12:00:00
#SBATCH --job-name=s6_find_core_groups
#SBATCH --output=../logs/%x_%j.out
#SBATCH --error=../logs/%x_%j.out


module load anaconda3/gpu/new
source $(conda info --base)/etc/profile.d/conda.sh
conda activate chromni

export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

cd ../
python -u s6_signature.py -c config_cGASKO_vs_con.yaml 
python -u s6_signature.py -c config_TAU_vs_con.yaml 
date
echo 'all done'

