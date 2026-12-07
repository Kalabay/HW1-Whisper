import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "openai/whisper-large-v3"
REVISION = "06f233fe06e710322aca913c1bc4249a0d71fce1"
WEIGHTS_SHA256 = "a8e94b85976e5864ba3e9525c7e6c83b2a1eca42d4b797a0c7c24d778e40fd95"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8388608), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_model():
    target = ROOT / "models" / "whisper-large-v3"
    snapshot_download(
        MODEL_ID,
        revision=REVISION,
        local_dir=target,
        allow_patterns=["*.json", "*.txt", "model.safetensors", "README.md"],
        ignore_patterns=["*fp32*"],
        max_workers=4,
    )
    weights = target / "model.safetensors"
    if sha256(weights) != WEIGHTS_SHA256:
        raise ValueError("Whisper weights checksum does not match the pinned upstream file")
    manifest = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "weights_sha256": WEIGHTS_SHA256,
        "weights_bytes": weights.stat().st_size,
        "format": "safetensors",
        "weight_dtype": "float16",
    }
    (ROOT / "models" / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Whisper large-v3 downloaded and verified", flush=True)


if __name__ == '__main__':
    prepare_model()
