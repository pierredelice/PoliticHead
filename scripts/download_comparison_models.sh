#!/bin/bash
# download_comparison_models.sh
# Downloads HuggingFace weights for models to compare against Qwen2.5-7B-Instruct.
# Run this ONCE on a login node (internet access required).
# Requires: huggingface-hub   (pip install huggingface-hub)
#           HF_TOKEN env var  (for gated models like Meta LLaMA / EuroLLM)
#
# Usage:
#   bash scripts/download_comparison_models.sh
#   bash scripts/download_comparison_models.sh mistral salamandra teuken eurollm
#   export HF_TOKEN=hf_xxxx
#   bash scripts/download_comparison_models.sh eurollm llama

set -e

MODELS_DIR="/zfs-home/202301034C/Iberlef2026/Grace/models"

if [ "$#" -eq 0 ]; then
    # Default to fair Spanish/multilingual instruction-tuned comparators.
    SELECTED_MODELS=(mistral salamandra teuken eurollm)
else
    SELECTED_MODELS=("$@")
fi

# Unset offline flags so HF Hub can reach the internet
unset HF_HUB_OFFLINE
unset TRANSFORMERS_OFFLINE

CONDA_BASE=/zfs-home/202301034C/anaconda3
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate semeval-qa311

has_hf_checkpoint() {
    local dir="$1"
    [[ -f "$dir/config.json" ]] && [[ -f "$dir/tokenizer_config.json" ]]
}

download_model() {
    local key="$1"
    local repo_id="$2"
    local out_dir="$3"
    local gated="${4:-0}"

    if has_hf_checkpoint "$out_dir"; then
        echo "$key already exists, skipping: $out_dir"
        return 0
    fi

    if [ "$gated" = "1" ] && [ -z "${HF_TOKEN:-}" ]; then
        echo ""
        echo "WARNING: $key is gated or requires Hugging Face agreement/token."
        echo "         Skipping because HF_TOKEN is not set."
        echo "         Repo: $repo_id"
        return 0
    fi

    echo ""
    echo "=== Downloading $key ==="
    echo "Repo   : $repo_id"
    echo "Target : $out_dir"

    if [ "$gated" = "1" ]; then
        MODEL_REPO_ID="$repo_id" MODEL_OUT_DIR="$out_dir" python - <<'EOF'
import os
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import HfHubHTTPError

repo_id = os.environ["MODEL_REPO_ID"]
out_dir = os.environ["MODEL_OUT_DIR"]
token = os.environ["HF_TOKEN"]

try:
    HfApi(token=token).model_info(repo_id)
except HfHubHTTPError as exc:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    print("")
    print(f"ERROR: Cannot access {repo_id} with the current HF_TOKEN.")
    if status == 403:
        print("Hugging Face returned 403 Forbidden.")
        print("Make sure the token belongs to the account that accepted the model terms.")
    else:
        print(f"Hugging Face returned HTTP status: {status}")
    raise SystemExit(2) from exc

snapshot_download(
    repo_id=repo_id,
    local_dir=out_dir,
    token=token,
    ignore_patterns=["*.pt", "original/*"],
)
print(f"{repo_id} downloaded.")
EOF
    else
        MODEL_REPO_ID="$repo_id" MODEL_OUT_DIR="$out_dir" python - <<'EOF'
import os
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id=os.environ["MODEL_REPO_ID"],
    local_dir=os.environ["MODEL_OUT_DIR"],
    ignore_patterns=["*.pt", "original/*"],
)
print(f"{os.environ['MODEL_REPO_ID']} downloaded.")
EOF
    fi
}

download_selected_model() {
    local key="$1"
    case "$key" in
        qwen)
            download_model \
                "qwen" \
                "Qwen/Qwen2.5-7B-Instruct" \
                "$MODELS_DIR/Qwen2.5-7B-Instruct" \
                0
            ;;
        deepseek)
            download_model \
                "deepseek" \
                "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" \
                "$MODELS_DIR/deepseek-r1-distill-qwen-7b" \
                0
            ;;
        llama)
            download_model \
                "llama" \
                "meta-llama/Llama-3.1-8B-Instruct" \
                "$MODELS_DIR/llama-3.1-8b-instruct" \
                1
            ;;
        glm)
            download_model \
                "glm" \
                "zai-org/glm-4-9b-chat-hf" \
                "$MODELS_DIR/glm-4-9b-chat-hf" \
                0
            ;;
        mistral)
            download_model \
                "mistral" \
                "mistralai/Mistral-7B-Instruct-v0.3" \
                "$MODELS_DIR/mistral-7b-instruct-v0.3" \
                0
            ;;
        salamandra)
            download_model \
                "salamandra" \
                "BSC-LT/salamandra-7b-instruct" \
                "$MODELS_DIR/salamandra-7b-instruct" \
                0
            ;;
        teuken)
            download_model \
                "teuken" \
                "openGPT-X/Teuken-7B-instruct-commercial-v0.4" \
                "$MODELS_DIR/teuken-7b-instruct-commercial-v0.4" \
                0
            ;;
        eurollm)
            download_model \
                "eurollm" \
                "utter-project/EuroLLM-9B-Instruct" \
                "$MODELS_DIR/eurollm-9b-instruct" \
                1
            ;;
        nemo)
            download_model \
                "nemo" \
                "mistralai/Mistral-Nemo-Instruct-2407" \
                "$MODELS_DIR/mistral-nemo-instruct-2407" \
                0
            ;;
        *)
            echo "ERROR: unknown model key '$key'." >&2
            echo "Valid keys: qwen deepseek llama glm mistral salamandra teuken eurollm nemo" >&2
            exit 1
            ;;
    esac
}

echo "================================================================"
echo "Download target directory: $MODELS_DIR"
echo "Selected models: ${SELECTED_MODELS[*]}"
echo "================================================================"

for model_key in "${SELECTED_MODELS[@]}"; do
    download_selected_model "$model_key"
done

echo ""
echo "================================================================"
echo "Download complete. Models in $MODELS_DIR:"
ls "$MODELS_DIR"
echo "================================================================"
