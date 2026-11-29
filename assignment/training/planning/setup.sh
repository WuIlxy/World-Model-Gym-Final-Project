#!/usr/bin/env bash
# One-time setup on a GPU machine (GCP Deep Learning VM or Colab), run from the repo root:
#   bash assignment/training/planning/setup.sh
set -euo pipefail
SUDO=$(command -v sudo || true)
$SUDO apt-get update -qq
$SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libegl1 libgl1 libgles2 libglib2.0-0 ffmpeg
python -m pip install -q "mujoco>=3.3,<4" "imageio[ffmpeg]>=2.30" "huggingface_hub>=0.34"
[ -f assets/sharpa/wave_01/right_sharpa_wave/right_sharpa_wave.xml ] || python scripts/fetch_assets.py
HF_HUB_DISABLE_XET=1 python - <<'EOF'
from huggingface_hub import hf_hub_download, snapshot_download
for f in ["jepa/smwm-c3/model.pt", "policy/df-smwm-c1-sigma04/policy.pt"]:
    hf_hub_download("YongYong/cis6280-stack-world-models-v2", f, local_dir="checkpoints")
snapshot_download("YongYong/cis6280-stack-datasets-v2", repo_type="dataset", local_dir="dataset",
                  allow_patterns=["goals/scripted-val300-every80/*", "onpolicy-smwm-c3/val-*"])
EOF
python -c "import torch; assert torch.cuda.is_available(), 'no GPU'; print('ready on', torch.cuda.get_device_name(0))"
