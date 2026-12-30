#!/usr/bin/env bash
# Run the paper's installation commands once per simulator on shared storage.
set -euo pipefail

root="${RPENT_ROOT:?Set RPENT_ROOT to the RUA-R1 workspace}"
hf="$root/envs/rl27/bin/hf"
if (( $# == 0 )); then
    echo "Usage: bash $0 SIMULATOR [SIMULATOR ...]" >&2
    exit 2
fi

for name in "$@"; do
    cd "$root/repos/RPent"
    case "$name" in
        libero)
            export LIBERO_CONFIG_PATH="$root/assets/libero-config"
            mkdir -p "$LIBERO_CONFIG_PATH" "$root/envs"
            "$hf" download facebook/sam3 sam3.pt --local-dir "$root/assets"
            ./rpent-install.sh install model-sam3 --venv "$root/envs/sam3"
            ./rpent-install.sh install robot-libero --venv "$root/envs/libero"
            "$root/envs/libero/bin/liberopro-download-assets" --skip-existing
            ;;
        robolab)
            cd "$root/repos/RLinf"
            UV_TORCH_BACKEND=cu128 bash requirements/install.sh embodied \
              --env robolab --torch 2.7.0 --install-rlinf --no-root --venv "$root/envs/robolab"
            git -C "${ROBOLAB_PATH:-$root/envs/robolab/robolab}" lfs pull
            cd "$root/repos/RPent"
            uv pip install --python "$root/envs/robolab/bin/python" \
              -e . pydantic-ai-slim==2.53.0 fastapi uvicorn httpx==0.28.1 jsonschema scipy pillow
            ;;
        metaworld|maniskill)
            uv venv --python 3.11 "$root/envs/$name"
            uv pip install --python "$root/envs/$name/bin/python" \
              -r "robots/rl/requirements/rl-$name.txt" pydantic-ai-slim==2.53.0 fastapi uvicorn httpx==0.28.1 jsonschema scipy pillow
            if [[ $name == maniskill ]]; then
                export MS_ASSET_DIR="$root/assets/maniskill"
                "$root/envs/maniskill/bin/python" -m mani_skill.utils.download_asset all -y
            fi
            ;;
        robopaint)
            paint="$root/assets/robopaint"
            player="artifacts/envs/1.0.5/linux/AgentArk-env-1.0.5-linux.zip"
            mod="artifacts/tasks/0100-0199/0107-RobotPainting/task-v1/env-1.0.5/linux/RobotPainting-task-v1-env-1.0.5-linux.zip"
            "$hf" download P90-RushB/AgentArk "$player" "$mod" --repo-type dataset --local-dir "$paint"
            unzip -qn "$paint/$player" -d "$paint"
            if [[ ! -e "$paint/runtime" ]]; then
                ln -s "$paint/AgentArk-env-1.0.5-linux" "$paint/runtime"
            fi
            chmod +x "$paint/runtime/AgentArk.x86_64"
            unzip -qn "$paint/$mod" -d "$paint/runtime/AgentArk_Data/Resources/Mods/all_tasks/RobotPainting"
            uv venv --python 3.10.12 "$root/envs/robopaint"
            uv pip install --python "$root/envs/robopaint/bin/python" \
              -r robots/rl/requirements/rl-robopaint.txt
            uv venv --python 3.11 "$root/envs/robopaint-reward"
            uv pip install --python "$root/envs/robopaint-reward/bin/python" \
              -e . pydantic-ai-slim==2.53.0 fastapi uvicorn httpx==0.28.1 jsonschema scipy \
              pillow==13.0.0 python-multipart torch torchvision transformers

            models="$root/assets/robopaint/models"
            "$hf" download facebook/dinov2-base config.json preprocessor_config.json model.safetensors \
              --revision f9e44c814b77203eaa57a6bdbbd535f21ede1415 \
              --local-dir "$models/dinov2-base"
            "$hf" download google/siglip-so400m-patch14-384 config.json preprocessor_config.json model.safetensors \
              --revision 9fdffc58afc957d1a03a25b10dba0329ab15c2a3 \
              --local-dir "$models/siglip-so400m-patch14-384"
            ;;
        robotwin)
            ./rpent-install.sh install robot-robotwin --torch-backend cu128 --venv "$root/envs/robotwin"
            "$root/envs/robotwin/bin/robotwin-download-assets" --output "$root/assets/robotwin"
            ;;
        robodojo)
            ./rpent-install.sh install robot-robodojo --torch-backend cu128 --venv "$root/envs/robodojo"
            if [[ ! -d "$root/assets/robodojo/.git" ]]; then
                git clone https://github.com/RoboDojo-Benchmark/RoboDojo.git "$root/assets/robodojo"
            fi
            "$hf" download RoboDojo-Benchmark/RoboDojo --repo-type dataset \
              --include 'Assets/**' --local-dir "$root/assets/robodojo"
            ;;
        *)
            echo "Unknown RUA-R1 simulator: $name" >&2
            exit 2
            ;;
    esac
done
