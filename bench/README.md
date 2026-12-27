# Repeating the measurements

TORGO is free for academic, non-profit use. Download its four archives (F, M, FC, MC) from the [University of Toronto](https://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html). `torgo.py` says where to put them. Audio, trained models and results stay outside this repository, in `~/Library/Application Support/heard`.

- **Prepare:** `uv run python bench/torgo.py unpack F` (and `M`, `FC`, `MC`), then `manifest` and `controls`.
- **Version 1, Whisper:** `bench/run.py base M01`, `bench/run.py train M01 v1`
- **Version 2, Parakeet and the vote:** `bench/parakeet.py train M01 v2`, then `bench/parakeet.py pair M01 v2 first=v1 second=v2`
- **Voice commands:** `bench/commands.py score M01,M04`, then `bench/commands.py table`
- **Other people's voices, fewer recordings:** `bench/shared.py`, `bench/few.py`
- **Tables:** `bench/compare.py "whisper-large-v3-turbo--standard" "both--v2"`

Choose new ideas on M02 and F03 only (`inner=1`). The other six have been used for versions 1 and 2 and for commands, so they are no longer fresh.
