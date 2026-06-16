#!/usr/bin/env bash
# source this before any make target
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"

export RADARSEG_ROOT="$HOME/Autonomy/radarseg"
export RADAR_DATA="$RADARSEG_ROOT/data/radarscenes"
export RADAR_PREPARED="$RADARSEG_ROOT/data/prepared"

# radarscenes devkit: pip install radarscenes
# pointnet2_ops: pip install pointnet2_ops  (or build from source)

echo "radarseg env ready | CUDA $CUDA_HOME | RADAR_DATA=$RADAR_DATA"
