# Second model and extra voices (26 December 2026)

Goal: beat version 1 (personal Whisper) on the same TORGO test clips, and find out whether other people's voices help.

## Rules
- Settings are chosen on M02 and F03 only, on a fifth of their *training* wording held back ("inner"). The test clips are not used.
- Then one run on the other six speakers. They were already used once to score version 1, so this is their second use.
- Report every speaker, and every idea that failed.

## Frozen before the test run
- Second model: `dys-asr/parakeet-rnnt-0.6b-all-syn-chunk-cutout-soup` (CC BY 4.0). Trained on Speech Accessibility Project speech and synthetic speech, not on TORGO. Picked because it is its makers' best published model.
- Personal training for it: add-on on encoder attention, rank 16, learning rate 1e-3, 8 passes. Tried: 1e-4 x4, 3e-4 x4, 3e-4 x8, 3e-4 x16, 1e-3 x8.
- Vote: both personal models suggest texts, both score every suggestion, scores are added with weight 1. Weights 0.7 to 2 were about equal. (Found later: the library returned one Whisper guess, not five, so each clip had two guesses at most. The test ran that way.)
- Main comparison: vote against version 1, on capped sentence words wrong and on single words fully right.

## Extra voices (tuning speakers, inner split)
- Whisper trained on the seven other TORGO patients first, then on the person: no better than the person alone (21.9% against 22.7% sentence words wrong, 48.4% against 49.3% single words right).
- Done after the freeze: healthy voices, small recording counts and ordinary Parakeet. Results are in `RESULTS.md`.
