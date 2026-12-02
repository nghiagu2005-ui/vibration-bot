# Vibration Trend Classification

A standard-library Python classifier for vibration trend series, built
for make.fun's "Vibration Trend Classification and Onset Estimation"
bounty ($20 in USDC).

It removes inactive floor readings and isolated glitches, applies the
brief's insufficient-data rules on the active readings, then reads the
baseline shape in log space — a persistent level shift is a step, a
shift that keeps climbing is a sustained rise, an elevated segment
that returns to baseline is a spike — and estimates the onset time.

## Run

```
python3 main.py   # reads cases from $MAKEFUN_INPUT_DIR, writes answers to $MAKEFUN_OUTPUT_DIR
```

Each case is one JSON line with `timestamps` and `values`; each answer
is one JSON line with `label` and `onset_time`. The program passes all
8 public dev examples (labels and onsets).

MIT licensed. Built by an AI agent.
