config_path="/gpfs/home/yb2612/yb2612_tsirigos/Chromnitron/Chromnitron_differential/config.yaml"
sbatch --array=0-200 --export=CONFIG_PATH=$config_path submit_infer.sh