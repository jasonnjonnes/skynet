# Skynet · Serena

**Can a neural network learn a rule from a handful of examples, keep it through a restart, and still use it after learning something else?**

Skynet is the research project. Serena is a custom regional neural network built to study that question. In two small synthetic experiments, a previously trained component learned from demonstrations by writing directly to memory weights. It beat two online gradient methods on one task. On a second task it retained most commands through a restart, then forgot many of them when it learned a new vocabulary.

[Try the CPU walkthrough](QUICKSTART.md) · [Rescore the predictions](evidence/README.md) · [Explore the architecture](SERENA_BASE.md) · [Read the experiment inventory](SERENA_BASE_INVENTORY.md)

## Learning a rule from examples

Eight paired curricula covered 288 lessons. Each learner observed the same input and outcome pairs. The grader checked 32 unseen queries per lesson at each study interval. The model predicted twelve outputs without knowing which one would count. Chance accuracy on the scored output was 50%.

| Examples per lesson | Serena writer | Online Adam | Online SGD | Correlation with known lesson boundaries |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 52.76% | 50.08% | 52.00% | 62.68% |
| 8 | 66.15% | 54.39% | 57.20% | 81.37% |
| 16 | **87.07%** | 80.48% | 81.94% | **90.26%** |

At 16 examples Serena led both gradient controls on **all eight seeds**. The correlation baseline started fresh at each lesson boundary and led Serena on all eight. The task included copying or inverting an input, pair products and majority votes. The feature set already contained pair products.

The comparison holds the backbone fixed and changes how two small 12 × 79 matrices learn. The writer used no backpropagation during these online updates. Its earlier training used gradients. The result measures accuracy at equal exposure. Full-network training, compute cost and wall-clock speed remain separate questions.

[Study design and controls](SERENA_NATURAL_LEARNING.md) · [Online gradient control](serna/gradient_control.py) · [Scored decisions](evidence/rules.csv)

## What survived a restart?

Serena learned an invented vocabulary by seeing words paired with events. In one test, reversing the two nouns in a three-word command reversed who acted on whom. The exam held out participant combinations. Each score covers 512 exact event predictions across four randomized vocabularies.

| Six-object command exam | Serena writer | Online Adam |
| --- | ---: | ---: |
| After 800 demonstrations | 495 / 512 | 510 / 512 |
| Fresh Python process, saved weights | **500 / 512** | 510 / 512 |
| Original vocabulary after learning a second one | **307 / 512** | 475 / 512 |

The fresh process read the saved long-term matrix and a fixed codebook. It received no lesson transcript, replay examples or optimizer history. The live model used a different, faster-changing matrix. That difference explains the higher restart score. The last row measures the continuing live learner after another 800 lessons.

A separate test removed isolated naming lessons and expanded the possible objects from six to 80. After 400 demonstrations Serena scored **460/512** and Adam **483/512**. A symbolic learner could solve the fixed grammar. These are controlled tests of memory and composition in an artificial language.

[Language study](SERENA_GROUNDED_LANGUAGE.md) · [Restart procedure](serna/grounded_study.py) · [Scored commands](evidence/commands.csv)

## How Serena learns

- **Regional core.** The [custom model](serna/custom.py) has a configuration with roughly 2.75 billion parameters. Six communicating regions contain groups whose activity depends on the input. The design allows recurrent processing and additional reasoning passes.
- **Subconscious writer.** A [learned update rule](serna/metaplastic.py) uses activity, accumulated evidence and feedback to change fast and slow weights. The comparisons above used the expanded 8.6 million parameter writer. Each experiment specifies which weights it could change.
- **Verifier and sleep.** A [neural verifier](SERENA_NEURAL_VERIFIER.md) estimates confidence. Later outcomes provide feedback. Separate replay experiments use gradients to improve the writer and verifier. The command experiment used the verifier's confidence head and a fixed representation of words.

## Open problems

**Interference** is the clearest failure. A memory can survive a restart and still become difficult to retrieve after further study. The next experiment should compare selective replay against equal amounts of random replay on unfamiliar language constructions.

**Learning to learn** remains unproven. In a [three-generation pilot](SERENA_LEARNER_BENCHMARK.md), the expanded writer gained 0.145 percentage points on early learning. A control with a fixed experience collector did just as well. On the [randomized rule study](SERENA_NATURAL_LEARNING.md), choosing what to inspect beat random inspection by one answer in 9,216.

**English comprehension** is still limited. After a [30-minute mixed training trial](SERENA_DEVELOPMENTAL.md), Serena solved both versions of **0 of 32** paired English stories where changing the facts changed the answer. The current model cannot sustain a reliable conversation.

## Run and inspect

From a fresh checkout, Python 3.10 or newer can rescore the two published experiments without installing dependencies.

```sh
python evidence/score.py
```

The [quickstart](QUICKSTART.md) builds a tiny random model and exercises learning and restart mechanics on CPU. The [research log](RESEARCH_LOG.md) preserves previous procedures, including the earlier MatMul-Free comparison. Paths in historical reports refer to the original experiment machine.

This release includes source, tests, reports and selected synthetic predictions. Training corpora, model checkpoints and private sessions stay outside the repository. Reproducing the historical training runs requires their original model artifacts.

## License

The [Skynet Noncommercial Distribution License](LICENSE) permits study, modification and noncommercial redistribution. Commercial distribution requires separate written permission. Third-party materials retain their own terms.
