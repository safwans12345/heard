# First version

**Goal.** Someone whose speech ordinary dictation gets wrong can record sentences, fix the text, train, see an honest before-and-after score, then dictate or have a sentence repeated in a clear voice. All on their own Mac, no code, nothing uploaded.

**Scope now.** Local app plus a benchmark on TORGO (public recordings of people with cerebral palsy or ALS). No real users, no publishing.

## Decisions
- Start from OpenAI's open Whisper model and train a small add-on (LoRA) per person, as Condado and Lobo did (arXiv 2611.11327).
- Local web page served from the computer to itself. Audio is turned into WAV in the browser, so no extra tools are needed.
- Private data lives in `~/Library/Application Support/heard`, never in the repo.
- The app keeps a set of sentences aside, never trains on them, and only switches to the personal model if it makes fewer mistakes on them.

## Benchmark rules (fixed before any result)
- One model per speaker. Test sentences never appear in that speaker's training set, compared as text, so repeats and second-microphone copies can't leak.
- Settings are picked on development speakers only, then frozen for the rest.
- Same scoring and text clean-up for the standard and personal model.
- Report every speaker, including any who got worse. Report single words and sentences separately.

## Done when
- Standard and personal error rates exist for every TORGO speaker with enough usable clips.
- The whole flow works in a real browser with TORGO audio standing in for a person.
- Tests cover leakage, scoring, storage and the "keep the standard model if it isn't better" rule.

## Settings frozen
Tried on M02 and F03 only. 4 passes at learning rate 3e-4: sentence words wrong 29.3% to 15.9%. 8 passes at 1e-4: 29.3% to 16.5%, twice the time. A tie on this little data, so the faster one is used for everyone. The other six speakers were trained once, after this was committed.
