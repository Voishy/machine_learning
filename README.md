# Voishy machine learning

The scoring test for Voishy, a pronunciation practice app first built at Bangkit 2023 (team CH2-PS580). It measures, without a person in the loop, whether a scoring method agrees with expert ratings on the public speechocean762 dataset. See the [spec](docs/specs/scoring-test.md) and the [method](docs/methodology.md).

What came before: [the 2023 version](docs/legacy.md).

```bash
pip install -e .[dev]
pytest -q
pip install -e .[asr]
voishy-score --method matching_2023 --split train --sample 200
```

## The phoneme method (beta)

It rates how well each expected sound was said, then each word and the whole recording. It needs the trained model file, which is not published yet.

```bash
pip install -e .[phoneme]
VOISHY_WEIGHTS=voishy-beta.safetensors python -c "
from pathlib import Path
from voishy_scoring.methods.phoneme import Phoneme
print(Phoneme().score(Path('recording.wav'), 'She sells sea shells'))"
```

On a computer with two CPU cores and no GPU, a recording of a few seconds takes about 3.5 seconds. Memory use peaks at about 5.6 GB, because two copies of the 1.2 GB base model are loaded.

## Exit codes

`voishy-score` exits 0 when every blocking check passes, 1 when a check fails and 2 on a setup error. Only the manual `release-scoring` workflow uses the test half.

Most code in this repo is written with Claude (an AI coding agent) and reviewed by Nabiel Setiawan.
