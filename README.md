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

It rates how well each expected sound was said, then each word and the whole recording. **It is a beta: on the test half it passes 9 of 13 checks and flags only about one in four badly said words.** Read the [results](docs/results/2026-12-27-beta.md) first. A [second model](docs/results/2026-12-28-second-model.md) finds more of them among the speakers used for development, but it is not released.

```bash
pip install -e .[phoneme]
python -c "
from pathlib import Path
from voishy_scoring.methods.phoneme import Phoneme
print(Phoneme().score(Path('recording.wav'), 'She sells sea shells'))"
```

The first run downloads the trained model (604 MB) and its base model (1.2 GB). Set `VOISHY_WEIGHTS` to use a model file of your own.

On a computer with two CPU cores and no GPU, a recording of a few seconds takes 2 to 3.5 seconds. Memory use peaks at about 3 GB for recordings of up to 15 seconds. A longer recording needs more. On a CPU the weights stay in 16 bits and each layer is widened only while it runs, so score one recording at a time.

## The model for the phone (beta)

The Android app scores without a server. It uses a [smaller model](docs/decisions/2026-12-29-phone-model.md) in two ONNX files, 362 MB together. Read the [results](docs/results/2026-12-29-phone-model.md) first.

```bash
pip install -e .[phone]
python -m voishy_scoring.phone voishy-rater.safetensors out
```

This writes the two networks, the word list, the thresholds and a check file with expected results. `voishy_scoring.phone.Phone(Path("out"))` scores with them as the app does.

## Exit codes

`voishy-score` exits 0 when every blocking check passes, 1 when a check fails and 2 on a setup error. Only the manual `release-scoring` workflow uses the test half.

Most code in this repo is written with Claude (an AI coding agent) and reviewed by Nabiel Setiawan.
