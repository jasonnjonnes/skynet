# How much does Serena learn from 16 experiences?

**The practiced natural writer learned these rules faster than either one-pass gradient control.** On randomly sampled lessons its final accuracy led Adam and SGD in all eight matched curricula. A much simpler learner given clean lesson boundaries did better. Older memories and curiosity remain weak points.

## Randomly sampled study

| Method | 4 examples | 8 examples | 16 examples | Later, matched reminder | Oldest three lessons |
|---|---:|---:|---:|---:|---:|
| Natural writer | 52.76% | 66.15% | 87.07% | 58.53% | 55.60% |
| Adam | 50.08% | 54.39% | 80.48% | 54.94% | 57.16% |
| SGD | 52.00% | 57.20% | 81.94% | 55.54% | 56.29% |
| Simple correlation, fresh per lesson | 62.68% | 81.37% | 90.26% | — | — |

At 16 examples, natural learning led Adam by 6.59 percentage points and SGD by 5.12 points using unrounded scores. The lead over Adam ranged from 3.3 to 9.9 points across seeds. On the oldest lessons the order reversed on average. This benchmark measures sample efficiency. It does not compare wall-clock efficiency.

| Rule, 96 lessons each | Natural | Adam | SGD | Simple correlation |
|---|---:|---:|---:|---:|
| Copy or invert one input | 100.00% | 98.14% | 98.08% | 100.00% |
| Signed product of two inputs | 97.43% | 87.92% | 89.36% | 100.00% |
| Three-input majority vote | 63.77% | 55.37% | 58.40% | 70.77% |

The natural learner went from 57.76% with a partial reminder to 58.53% with its own choice of extra detail. At equal cost a random choice scored 58.52%, a difference of **one correct answer in 9,216**. It asked for a detail on 142 of 144 distinct decisions, choosing the informative feature on 48. With all details available it scored 61.15%. When only the original partial cue was presented again immediately after the sensory update and a second state reset, accuracy was 58.18%. The active policy shows no convincing selection advantage on the natural path here.

The strongest next experiment would use independently generated streams with unpredictable transitions and measure delayed performance of the *same* inquiry policy against random exploration, a fixed rolling window of recent observations, and the boundary-aware correlation method. The three-input cases and older lessons give measurable targets for improvement.

## What changed in Serena

[WorldLearner.recollect](serna/world_learner.py) connects the [sensory association matrix](serna/sensory_links.py), neural verifier, existing reading-value network and [new inquiry policy](serna/recall_inquiry.py). This implements the [recollection and curiosity proposal](SERENA_RECALL_CURIOSITY.md) for signed sensory inputs in the world model.

An incomplete observation evokes a pattern. A second internal pass follows the sensory echo while retaining the original perception. For each missing sensor, the model separately considers both possible values. The neural verifier estimates confidence and learning potential. An inquiry network, shared by all sensors, uses these signals, predicted changes and agreement between possible recalled weights to estimate the benefit of observing each detail. It can stop if the expected benefit fails to cover the cost. It can repeat the process after seeing a new detail. The callback receives only the requested coordinates.

An actual observation strengthens the association from the original partial cue to the enriched perception. Guessed answers never enter this write. The next prediction, ordinary inquiry and subsequent writer feedback can use the recalled state. An unanswered reminder cannot increment the lesson count. When starting without an experience history, ordinary prediction now blends recalled weights with the core prior. The memory-only benchmark explicitly suppresses the core prior in that part of the test so that it can measure the contents of the associations.

The policy learned in a separate sleep phase. It compared the prediction error on eight later, already experienced readings with and without each possible sensory observation. The target was the reduction in mean squared probability error across all 12 outputs. The 144 practice rows include two possible episodes per identical decision input, giving 72 distinct choices. Policy training used 120 AdamW steps. There was no policy or writer training on evaluation questions. The saved policy is an experimental module. The default checkpoint and chat behavior are unchanged.

## What the two learning methods actually did

- **Natural learning.** The previously practiced 8,612,675-parameter [metaplastic writer](serna/metaplastic.py) proposed local changes from activity, prior evidence, surprise and verifier feedback. Each trial held the writer's own parameters fixed and used no autograd on this path. This writer had previously been trained with gradients.
- **Backpropagation.** The [gradient control](serna/gradient_control.py) replaced the local writer. It took one ordinary binary cross-entropy update per reading on the same fast and slow 12 by 79 matrices using PyTorch Adam or SGD. Optimizer state continued between lessons. The regional model, observations, starting matrices, context estimation, concept network, verifier, association mechanism and prediction timing were common. This compares online update rules with a fixed regional backbone. It says nothing about the winner against full-network or multi-epoch training.
- **Controls.** The original comparison disabled an extra matching-pursuit circuit fitter in both arms. A secondary comparison enabled it for both. A further audit kept both local matrices fixed while the shared paths, including evidence accumulation and the learned concept network, continued processing observations. A simple signed-correlation rule selected one input or pair product per output from the current lesson. This last control gets a fresh start at every lesson boundary and has no long-term memory.
- **Calibration.** A separate development curriculum selected Adam's learning rate from 0.003, 0.03, 0.15 and 0.5. The selected rate was 0.03 without the fitter and 0.5 with it. The latter reached the upper edge of the grid. A follow-up selected SGD's rate of 0.3 from 0.03, 0.3, 3 and 10. The randomized repeat reused these settings and the frozen policy.

## What Serena saw

Eight evaluation seeds each generated six independent streams of six consecutive lessons. Each learner received the same 16 signed input and observed output pairs per lesson, without knowing the rule, graded output, lesson identity or correct sensor to inspect. The learner retained its state across all six lessons. Each lesson had 32 private queries in a separate input partition, with no feedback. The grader scored the balanced focal output among twelve predictions after forecasts were saved. Chance was 50%. Each condition had 288 lesson instances and 9,216 focal answers, with the eight seeds as the replication units.

The three families were signed copying, a signed product of two inputs, and a majority vote over three signed inputs. These use synthetic features and the model already has a basis containing all individual inputs and pair products. The task measures narrow rule acquisition. It does not test reading, conversation or broad comprehension.

The original test presented all eight combinations of three relevant inputs in each block of eight. The balanced structure can reveal which inputs matter. The follow-up preserved the first observation, rule, hidden details and exact exam, and sampled the other 15 observations without replacement independent of the rule. All private queries remained balanced. Each prediction is computed independently of other queries. The repeat is a sensitivity check on the same eight test seeds.

## Original balanced study

| Method | 8 examples | 16 examples |
|---|---:|---:|
| Natural writer | 65.57% | 85.41% |
| Adam | 55.53% | 80.63% |
| SGD | 58.00% | 81.75% |
| Shared paths, fixed local matrices | 53.15% | 78.13% |
| Natural writer plus extra fitter | 65.51% | 85.23% |
| Adam plus extra fitter | 57.16% | 82.00% |
| Simple correlation, fresh per lesson | 79.12% | 85.13% |

Without the fitter, the natural writer led Adam and SGD at 16 examples on every seed. The original writer versus Adam difference was 4.77 percentage points before rounding. The shared paths alone accounted for much of the performance. The writer improved the result over that control by 7.28 points. At 16 examples it achieved 100% on copying, 98.50% on products and 57.71% on majority votes.

## What survived a fresh state

After six lessons, each test created a new in-memory stream containing only the learned associative links and their fixed projection. No raw examples, ordinary fast or slow heads, active recall, lesson IDs, optimizer or verifier history crossed over. This is a state reset within the process. It does not establish persistence after closing the application.

Pairs of lessons shared the same first observation except for one detail. Three sensors were hidden, including that detail. Choosing it identifies the episode but doesn't reveal the rule or any graded answer. The policy could inspect one sensor at a cost of 0.001 or stop. It made the same choice for both episodes before seeing the selected value. The matched comparison supplied each gradient arm the exact same sensor that the natural arm chose. A random policy used the same number of inspections per case.

| Balanced study, no extra fitter | Natural | Adam |
|---|---:|---:|
| Original incomplete reminder | 58.08% | 55.19% |
| Same chosen detail | 59.15% | 55.48% |
| Same chosen detail on oldest three lessons | 54.25% | 57.86% |
| All sensory details | 61.87% | 56.18% |
| Independent choice by each arm | 59.15% | 55.39% |
| Equal-cost random choice | 59.36% | 55.76% |
| Immediate second reset and original cue after own choice | 58.60% | 55.23% |

The natural arm beat Adam on overall matched recall in seven of eight seeds. Adam led on the oldest three lessons in every seed. The natural arm chose to look 97.92% of the time and picked the distinguishing feature in 31.94% of all cases. Its choice trailed random by 0.22 points. With the extra fitter the natural arm also trailed random, 62.87% versus 63.27%. An interesting exception was Adam with the fitter, which picked the distinguishing detail 94.44% of the time and scored 59.56% versus 58.57% for random. That isolated result needs replication. The inquiry phase followed acquisition. None of these comparisons establishes that self-directed questions improve initial learning.

## Reproduce

Run in WSL from this checkout with the original metaplastic base active. Use a new output directory. The first command runs the four original conditions, the second adds the controls and the third reuses the practiced policy and learning rates with randomized examples.

```sh
source .venv-gpu/bin/activate
export CUBLAS_WORKSPACE_CONFIG=:4096:8
archive=/mnt/d/Skynet-Training/serena-learner-benchmark-20261213
out=/mnt/d/Skynet-Training/serena-recall-learning-repeat
python -m serna.lesson_study --archive "$archive" --output "$out"
python -m serna.lesson_audit --archive "$archive" --output "$out"
python -m serna.random_study --archive "$archive" --output "$out"
python -m serna.lesson_grade "$out"
python -m serna.lesson_grade "$out/random"
python -m unittest tests.test_recall_lessons tests.test_recall_inquiry tests.test_gradient_control tests.test_lesson_study
```

Original artifacts are under `D:\Skynet-Training\serena-recall-learning-20261213`. Each study stores its plan, raw predictions, SHA-256 checksums and results. The original policy is `inquiry.safetensors`. Load it with `RecallPolicy.load(path, base.table.device)` and pass it to `base.net.recollect` in an associative world stream. The tested writer comes from the first previously trained expanded lineage, generation three, with digest starting `7ed3c35119fd`. The parent base starts `9e8da6451d5c`. GPU cumulative sums can vary slightly between runs.

[Generator](serna/recall_lessons.py) · [Main comparison](serna/lesson_study.py) · [Extra controls](serna/lesson_audit.py) · [Randomized repeat](serna/random_study.py) · [Private grader](serna/lesson_grade.py) · [Correlation control](serna/lesson_baseline.py)
