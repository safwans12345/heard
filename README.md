# Heard

Speech recognition that learns one person's voice, for people whose speech ordinary dictation gets wrong (cerebral palsy, ALS, stroke, Parkinson's). It runs on your own Mac and doesn't upload your recordings.

![The Commands page, with commands such as "Send" and "Undo" and a big Record button](docs/commands.jpg)

Tested on public research recordings of people with cerebral palsy or ALS. These are averages over the six speakers not used to choose settings:

| | Standard Whisper | Heard |
|---|---|---|
| Words wrong in sentences | 29.4% | **17.1%** |
| Single words fully right | 39.7% | **64.9%** |

The hardest speaker to understand still had 36% of sentence words wrong. Every speaker, every failed idea and the limits are in [RESULTS.md](RESULTS.md).

> **Early version. No real user has tried it yet.** It makes mistakes, and some change the meaning. Don't rely on it to call for help, give consent or make medical decisions. It is not a medical device.

## What it does
1. **Teach.** Read sentences aloud, or load recordings you already have. About 50 is a useful start.
2. **Check.** Make sure the text matches what was said.
3. **Train.** Two speech models learn the voice and vote on every sentence. Heard tests them on sentences it kept aside, and only uses them if they make fewer mistakes than the standard model.
4. **Use.** Speak, and it types what you said or repeats it in a clear voice.
5. **Type into any app.** A small button floats above your other apps. Press it or Control-Option-Space, or go hands-free, and your words appear where your cursor is.
6. **Commands.** Record any word or sound three times and choose what it does: press a key, type a phrase, say something aloud, open an app or stop listening. Sounds don't have to be words.

## Run it
You need an Apple-chip Mac, about 7 GB of free space and [uv](https://docs.astral.sh/uv/). It was built on a Mac with 24 GB of memory and hasn't been tried on less.

```bash
git clone https://github.com/safwans12345/heard.git
cd heard
uv run heard
```

The first run downloads two open speech models (4.1 GB). After that it works offline.

**Typing into other apps** uses a small helper that is built on your Mac the first time. That needs Apple's free command line tools (`xcode-select --install`). macOS then asks you to allow Heard Keys to use the microphone and Accessibility.

## Privacy and safety
- Recordings and models stay in `~/Library/Application Support/heard`. Deleting a voice in the app removes them.
- The page only answers your own computer.
- What you say to the typing button isn't saved.
- Dictation never presses Return or Tab. Only a command you made can.
- It won't type into password boxes, or into a different app from the one in front when you spoke. Words it can't type are copied instead, which replaces what was on your clipboard.

## Built on
Heard downloads these models from their makers and doesn't redistribute them.
- [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) by OpenAI (MIT).
- [Parakeet for dysarthric speech](https://huggingface.co/dys-asr/parakeet-rnnt-0.6b-all-syn-chunk-cutout-soup) by dys-asr (CC BY 4.0), trained on recordings from the [Speech Accessibility Project](https://speechaccessibilityproject.beckman.illinois.edu/) and synthetic speech. It is built from NVIDIA's [Parakeet](https://huggingface.co/nvidia/parakeet-unified-en-0.6b), which is under the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/). Both sets of terms apply if you use or share the model.
- The personal training method from Paulo Condado and Fernando Lobo, [arXiv 2611.11327](https://arxiv.org/abs/2611.11327). Heard uses its own code.
- [TORGO](https://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html) for testing: Rudzicz, Namasivayam and Wolff (2012), *Language Resources and Evaluation* 46(4). Free for academic, non-profit use. No TORGO audio, or model trained on it, is included here.
- [Atkinson Hyperlegible Next](https://www.brailleinstitute.org/freefont/) by the Braille Institute (SIL Open Font License, [included](heard/static/ATKINSON-OFL.txt)).

## Help
The most useful things right now are people with impaired speech, or the speech therapists who work with them, saying what gets in the way, and tests on speakers it has never seen. Please don't post anyone's recordings in an issue.

To run the tests: `uv run pytest -q`. To repeat the measurements: [bench/README.md](bench/README.md).

Code: [MIT](LICENSE).
