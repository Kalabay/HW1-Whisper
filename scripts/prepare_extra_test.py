from pathlib import Path
import hashlib
import io
import json

import pyarrow.parquet as pq
import soundfile as sf

root = Path(__file__).resolve().parents[1]
source = json.loads((root / 'manifests/golos-source.json').read_text())
metadata = next(item for item in source['selected_files'] if Path(item['path']).name.startswith('test-'))
rows = []
index = 0
for batch in pq.ParquetFile(root / 'data/golos/source' / metadata['path']).iter_batches(batch_size=32, columns=['audio', 'transcription']):
    for row in batch.to_pylist():
        if 64 <= index < 192:
            samples, rate = sf.read(io.BytesIO(row['audio']['bytes']), dtype='float32')
            target = root / 'data/golos/extra-test' / f'{index:05d}.wav'
            target.parent.mkdir(parents=True, exist_ok=True)
            sf.write(target, samples, rate, subtype='PCM_16')
            rows.append({'id': f'golos-extra-test-{index:05d}', 'audio': target.relative_to(root).as_posix(), 'text': row['transcription'], 'sample_rate': rate, 'duration_seconds': len(samples) / rate, 'sha256': hashlib.sha256(target.read_bytes()).hexdigest(), 'dataset_id': source['dataset_id'], 'revision': source['revision'], 'source_file': metadata['path'], 'source_row': index, 'original_audio_path': row['audio'].get('path')})
        index += 1
    if index >= 192:
        break
assert len(rows) == 128
hashes = {row['sha256'] for row in rows}
assert len(hashes) == 128
for split in ['train', 'validation', 'test']:
    old = [json.loads(line) for line in (root / f'manifests/golos-{split}.jsonl').read_text().splitlines()]
    assert not hashes & {row['sha256'] for row in old}
(root / 'manifests/golos-extra-test.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
print(len(rows), sum(row['duration_seconds'] for row in rows), 'seconds;', sum(row['text'] is not None for row in rows), 'with references; no audio hash overlaps')
