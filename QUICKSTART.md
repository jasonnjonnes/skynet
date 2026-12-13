# Try Serena on a CPU

Run these commands from the repository root in a Linux or WSL shell. The
examples generate their own data and weights. After installation, they run
offline.

## Set up Python 3.12

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.4 safetensors==0.8.0 tokenizers==0.19.1
```

## Build and probe a small regional model

```sh
python -m serna custom init --size tiny --seed 7 --output .serna/tiny
python -m serna custom probe --device cpu --checkpoint .serna/tiny
```

The first command writes a randomly initialized model with 123,877 parameters.
Use a new output directory for each initialization. The second command loads
it in a fresh process. Look for `"passed": true` in the JSON. The probe checks
that an observation changes the session weights, disabling writes keeps them
fixed, and restoring an in-memory snapshot reproduces the next state. The
model has had zero training steps. This checks mechanics only.

## Check the learning experiment

```sh
python -m unittest -v tests.test_lesson_study tests.test_recall_lessons \
  tests.test_recall_inquiry tests.test_gradient_control \
  tests.test_base.SerenaBaseTests.test_study_and_next_sleep_share_weights_and_persist_without_overwriting_parent
```

Expect 22 tests and `OK`. These tests use separate small fixtures. They check
that study inputs and exam questions stay disjoint, the online writer path
runs without backpropagation, and the Adam control bypasses the writer.
They also test how stored associations affect fresh predictions and whether
the model saves and reloads changes after sleep.

## What requires trained weights?

The [reported accuracy comparison](SERENA_NATURAL_LEARNING.md) used a trained
regional base and a specific writer from the [generation archive](SERENA_LEARNER_BENCHMARK.md).
[Studio](SERENA_BASE.md) needs a complete base generation, including the
tokenizer and learned state. These historical artifacts are outside the
repository. The tiny checkpoint cannot reproduce those scores or run Studio.
