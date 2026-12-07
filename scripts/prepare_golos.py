import argparse
import hashlib
import io
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import snapshot_download

from prepare_assets import sha256

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Prepare fixed train, validation and test subsets of the Golos ASR corpus.")
    parser.add_argument("--train", type=int, default=512)
    parser.add_argument("--validation", type=int, default=64)
    parser.add_argument("--test", type=int, default=64)
    args = parser.parse_args()
    source = json.loads((ROOT / "manifests" / "golos-source.json").read_text())
    destination = ROOT / "data" / "golos" / "source"
    snapshot_download(
        source["dataset_id"],
        repo_type="dataset",
        revision=source["revision"],
        local_dir=destination,
        allow_patterns=[item["path"] for item in source["selected_files"]] + ["README.md", "dataset_infos.json"],
        max_workers=3,
    )
    for split in ["train", "validation", "test"]:
        count = getattr(args, split)
        if count < 1:
            parser.error("Sample counts must be positive")
        metadata = next(item for item in source["selected_files"] if Path(item["path"]).name.startswith(split + "-"))
        parquet_path = destination / metadata["path"]
        if sha256(parquet_path) != metadata["sha256"]:
            raise ValueError(f"Upstream parquet checksum mismatch: {split}")
        parquet = pq.ParquetFile(parquet_path)
        records = []
        for batch in parquet.iter_batches(batch_size=32, columns=["audio", "transcription"]):
            for row in batch.to_pylist():
                if len(records) >= count:
                    break
                index = len(records)
                audio_data = row["audio"]["bytes"]
                if not audio_data:
                    raise ValueError("Expected embedded audio bytes in the pinned Golos parquet")
                samples, rate = sf.read(io.BytesIO(audio_data), dtype="float32")
                target = ROOT / "data" / "golos" / split / f"{index:05d}.wav"
                target.parent.mkdir(parents=True, exist_ok=True)
                sf.write(target, samples, rate, subtype="PCM_16")
                records.append({
                    "id": f"golos-{split}-{index:05d}",
                    "audio": target.relative_to(ROOT).as_posix(),
                    "text": row["transcription"],
                    "sample_rate": rate,
                    "duration_seconds": len(samples) / rate,
                    "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                    "dataset_id": source["dataset_id"],
                    "revision": source["revision"],
                    "source_file": metadata["path"],
                    "source_row": index,
                    "original_audio_path": row["audio"].get("path"),
                })
            if len(records) >= count:
                break
        if len(records) != count:
            raise ValueError(f"Requested {count} {split} samples but the source shard has only {len(records)}")
        manifest_path = ROOT / "manifests" / f"golos-{split}.jsonl"
        manifest_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records))
        print(f"{split}: {len(records)} files, {sum(row['duration_seconds'] for row in records):.1f} seconds; {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
