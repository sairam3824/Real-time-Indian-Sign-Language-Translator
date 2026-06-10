# Self-record Protocol

Use this when a target dataset is unavailable, license-restricted, too large, or not aligned with your intended vocabulary.

## Consent and Scope

Record only consenting participants. Tell participants the exact gloss list, storage location, intended use, and whether clips will be shared. For a prototype, keep videos local and train on extracted landmarks whenever possible.

## Capture Plan

- Start with 20-50 samples per gloss.
- Use at least 3 lighting setups.
- Record at 2-3 distances from the webcam.
- Keep one signer centered in frame.
- Capture both neutral speed and natural speed.
- Use a held-out test split by recording session, and ideally by signer.

## Command

```bash
python scripts/record.py --gloss HELLO --samples 30 --seconds 2.5 --output-dir data/raw/self_recorded
```

Then extract landmarks:

```bash
python scripts/preprocess.py --input-dir data/raw/self_recorded --output-dir data/processed --split train
```

## Suggested Starter Glosses

Use vocabulary that is useful but low-risk:

```text
HELLO
THANK_YOU
YES
NO
PLEASE
HELP
WATER
FOOD
HOME
SCHOOL
TODAY
TOMORROW
I
YOU
NAME
WHAT
WHERE
GOOD
BAD
SORRY
```

Add fingerspelling letters only if your source/recorded data has enough examples per letter.
