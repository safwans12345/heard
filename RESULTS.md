# Results, 26 December 2026

Tested on TORGO: eight people with cerebral palsy or ALS reading prompts aloud. Each person got their own models, tested only on wording those models had never been trained on.

**Version 2 gets about 83 of every 100 sentence words right for the average test speaker, up from 71 with standard Whisper.** The people who are hardest to understand gained most, and they still get many errors. Averages over the six speakers not used to choose settings:

| | Standard Whisper | Version 1 | Version 2 | Version 2 against version 1 (95% range) |
|---|---|---|---|---|
| Words wrong in sentences | 29.4% | 22.1% | **17.1%** | -5.1 points (-9.0 to -2.3) |
| Sentences fully right | 36.8% | 39.5% | **50.0%** | |
| Single words fully right | 39.7% | 49.5% | **64.9%** | +15.4 points (+9.4 to +20.9) |

Version 1 taught Whisper one person's voice. Version 2 also teaches a second open model: a Parakeet that others had already trained on roughly 1,000 people with impaired speech. When the two disagree, each scores both answers and the best joint score wins.

**These six speakers have now been used twice**, once per version. Version 2's settings were chosen without them and fixed first (`docs/plans/2026-12-26-second-model.md`), but a fresh set of speakers would be stronger proof. The ranges describe these six people, not everyone with impaired speech.

## Every speaker
Sentence words wrong / single words fully right:

| Speaker | Standard | Version 1 | Parakeet alone | Version 2 | Test clips (sentences, words) |
|---|---|---|---|---|---|
| F01 | 46% / 14% | 38% / 23% | 24% / 50% | 24% / 55% | 4, 22 |
| F04 | 1% / 76% | 2% / 78% | 3% / 73% | 2% / 80% | 25, 79 |
| M01 | 47% / 17% | 41% / 36% | 27% / 61% | 25% / 59% | 21, 64 |
| M03 | 3% / 82% | 3% / 83% | 2% / 86% | 1% / 88% | 25, 84 |
| M04 | 58% / 14% | 32% / 25% | 41% / 36% | 36% / 36% | 20, 73 |
| M05 | 21% / 35% | 17% / 52% | 16% / 72% | 15% / 72% | 30, 85 |
| M02 (tuning) | 39% / 17% | 18% / 35% | 24% / 71% | 13% / 67% | 22, 72 |
| F03 (tuning) | 13% / 46% | 13% / 52% | 14% / 66% | 9% / 63% | 35, 104 |

- M04 got worse on sentences than version 1 (36% against 32%).
- F04 and M03 were already understood well, so there was little to gain.
- Invented extra words are capped at the length of the sentence, so a model that makes up long runs of text can't dominate.

## How many recordings are needed?
M01, M04 and M05, sentence words wrong / single words fully right:

| Recordings | Version 1 | Version 2 |
|---|---|---|
| None (standard Whisper) | 42.1% / 22.1% | |
| 25 | 36.7% / 24.3% | 36.1% / 39.3% |
| 50 | 35.5% / 27.4% | 31.3% / 41.2% |
| 100 | 36.1% / 31.3% | 28.7% / 49.2% |
| All (285 to 346) | 30.1% / 37.5% | 25.2% / 55.6% |

**About 50 recordings now do what about 300 did in version 1.**

## Does training on other people's voices help?
Tried on the two tuning speakers, on sentences held out of their training recordings. None of the added voices shared wording with those sentences.

| First taught | Then the person's own recordings: 25 | 50 | 100 | All |
|---|---|---|---|---|
| Nothing extra | 26.9% / 39.1% | 27.3% / 41.8% | 23.2% / 41.6% | 22.7% / 49.3% |
| Healthy speakers, 1,750 clips | 24.7% / 40.1% | 27.3% / 43.5% | 25.8% / 46.9% | 23.1% / 50.5% |
| Seven other patients, about 1,700 clips | 26.7% / 40.1% | 26.6% / 38.4% | 25.1% / 47.1% | 21.9% / 48.4% |

One to two hours of other people's voices gave no reliable gain, healthy or not.

**Parakeet's impaired-speech training wasn't the reason for the gain either.** The same model without it, trained by NVIDIA on ordinary speech, did at least as well once it had learned the person (same two speakers, same held-out sentences):

| | Sentence words wrong | Single words fully right |
|---|---|---|
| Parakeet with impaired-speech training, personal | 21.7% | 61.0% |
| Ordinary Parakeet, personal | 14.8% | 61.3% |
| Whisper voting with the first | 18.2% | 67.0% |
| Whisper voting with the second | 16.4% | 63.2% |

The two votes are too close to call on two speakers, so the app keeps the one tested on all eight. What helped was a second, different model that learns one person well. This check ran after the main test, and the settings were tuned for the first Parakeet, not the ordinary one.

## Voice commands
A command is any word or sound the person has recorded a few times. TORGO speakers happened to record some single words more than once, so those stood in for commands: one recording to learn from, another to test. Settings came from M02 and F03 only and were fixed before the other six were scored, once.

Ten commands at a time, averaged over those six:

| | Heard | Usual method |
|---|---|---|
| Right command is the best match | **89.9%** | 71.4% |

The usual method here is our own short version of MFCC features with time alignment, the approach small voice-command programs tend to use. It isn't another program's code.

Heard doesn't always act on its best match. It has to be sure enough:

| | With dictation on | Commands only |
|---|---|---|
| Command said, right one done | 72.8% | 82.5% |
| Command said, wrong one done | 2.8% | 5.3% |
| Other single word set one off | 7.9% | 19.4% |
| Full sentence set one off | 0.0% | 0.3% |

| Speaker | Best match | Usual method | Right one done (dictation on) | Wrong one done |
|---|---|---|---|---|
| F01 | 88.9% | 83.8% | 76.1% | 4.9% |
| F04 | 94.7% | 67.4% | 82.6% | 1.5% |
| M01 | 84.7% | 59.1% | 62.2% | 3.3% |
| M03 | 95.3% | 89.5% | 90.9% | 3.3% |
| M04 | 86.5% | 53.2% | 49.9% | 2.7% |
| M05 | 89.2% | 75.4% | 75.2% | 1.2% |
| M02 (tuning) | 89.3% | 67.9% | 52.7% | 2.5% |
| F03 (tuning) | 95.3% | 74.1% | 75.1% | 0.9% |

- Fewer commands work better: best match is 93.1% with five and 85.6% with twenty (F01 had too few repeated words for twenty).
- Ignoring the written word, as for a sound that isn't a word, best match is 86.7%.
- On the four test speakers with enough repeats, a second recording raised best match from 88.7% to 92.0%. The app asks for three.
- These are lab words, and many sound alike ("sip", "slip"). A person choosing distinct commands may do better. Real sounds that aren't words, and a noisy room, are untested.

## Limits
- Read prompts in a lab, not conversation, phone calls or a noisy room.
- Eight people, small test sets, one training run per setting.
- Mistakes can change the meaning. "Don't ask me to carry an oily rag like that" came out as "Someone asked me to carry an oil here quickly."
- Some TORGO sentences are well-known test sentences that the models may have seen as text. That would help all of them.
- Sound-alikes such as "rain" and "reign" count as wrong.
- No real user has tried the app.

## Method
On an Apple M5 with 24 GB. A quarter of each person's prompts were held out by wording, and near-identical training sentences were removed. Both models get a small add-on per speaker (LoRA, rank 16). Whisper large-v3-turbo: 4 passes, learning rate 3e-4. Parakeet: 8 passes, 1e-3, on the attention layers that listen. Training took 1 to 8 minutes per model while other programs shared the graphics chip, and an answer takes about a second.

Reproduce: [bench/README.md](bench/README.md).

TORGO: Rudzicz F, Namasivayam AK, Wolff T. The TORGO database of acoustic and articulatory speech from speakers with dysarthria. *Language Resources and Evaluation* 2012;46(4):523-541.
