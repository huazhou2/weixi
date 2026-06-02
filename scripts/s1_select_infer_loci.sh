#!/bin/bash
#SBATCH --partition=cpu_short
#SBATCH --nodes=1
#SBATCH --mem=128G
#SBATCH --cpus-per-task=4
#SBATCH --time=0-12:00:00
#SBATCH --job-name=s1_select_infer_loci
#SBATCH --output=../logs/%x_%j.out
#SBATCH --error=../logs/%x_%j.out

module load anaconda3/gpu/new
source $(conda info --base)/etc/profile.d/conda.sh
conda activate chromni

cd ../

python -u s1_select_infer_loci.py -c config_cGASKO_vs_con.yaml
python -u s1_select_infer_loci.py -c config_TAU_vs_con.yaml 
