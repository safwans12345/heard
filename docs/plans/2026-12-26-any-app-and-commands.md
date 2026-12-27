# Typing into any app, and voice commands

Frozen 26 December 2026, before the six TORGO test speakers were scored for commands.

- **Typing:** a small Mac helper (`heard/mac/HeardKeys.swift`) with its own microphone and typing permission listens, asks Heard on this Mac, and types into the app in front. It never types Return by itself and refuses password boxes.
- **Commands:** three or more commands, three or more recordings each. A sound is compared with those recordings (two Whisper layers and Parakeet, time-aligned) and with the command's written word if it has one.
- **Settings** in `heard/commands.py` (`WORD`, `SOUND`, `SURE`) were fitted on M02 and F03 only. Certainty needed: 0.5 with dictation on, 0.2 with commands only.
- **Test:** `bench/commands.py`, random rounds over words a speaker happened to record more than once. Report every speaker, with the usual MFCC method beside it. This is a new task for the six speakers, but the same people as versions 1 and 2.
- **Checks:** app tests, a real text box in another app, password box refused, wrong app refused.
