# When does a reminder make you curious?

Imagine seeing a Super Nintendo on a store shelf. You remember playing Mario at home and a different game at a friend's house. You can almost hear the second game's opening music. Which game was it? Both episodes fit the console. The music could separate them. Remembering one detail has given you a reason to seek another.

The useful distinction for Serena is between **recognizing the cue**, **recovering a particular experience**, and **predicting whether another observation will help**. A strong signal for the first can coexist with a weak signal for the second. The third depends on which observations are available.

## How a memory can lead to a search

1. **Something comes to mind.** In a [human EEG experiment](https://pmc.ncbi.nlm.nih.gov/articles/PMC12364361/), incidental retrieval reinstated a sensory feature shared by multiple memories, while intentional retrieval produced more item-specific patterns. In a separate [autobiographical study](https://pubmed.ncbi.nlm.nih.gov/38963905/), people could judge within one or two seconds which words would help them access personal memories. Those judgments predicted later ease of recall. Neither result says that every spontaneous memory starts out vague.

2. **The memory takes shape.** [Human intracranial recordings](https://pubmed.ncbi.nlm.nih.gov/30819961/) linked successful recall with coordinated bursts of activity in medial temporal and cortical regions and the return of item-specific neural patterns. In [three object experiments](https://pubmed.ncbi.nlm.nih.gov/30643124/), people reconstructed conceptual features before visual details during associative recall. The order reversed when viewing objects. This offers one reason you might remember what a game was about before you can picture its title screen.

3. **You notice what is missing.** The [cue familiarity and accessibility account](https://pubmed.ncbi.nlm.nih.gov/11204106/) proposes an early judgment of familiarity followed by a judgment based on the fragments a search retrieves. [Accessible fragments can be wrong](https://pubmed.ncbi.nlm.nih.gov/8255951/). In [a study of failed recall](https://pubmed.ncbi.nlm.nih.gov/41734724/), people were more curious when an answer seemed close than when they thought they had never learned it. A feeling of knowing is an estimate of access to information. Confidence concerns a particular answer.

4. **You keep searching or look outside.** [Huebert and colleagues](https://pubmed.ncbi.nlm.nih.gov/40840399/) experimentally increased familiarity during recall failure. People reported greater curiosity, spent more limited opportunities to identify the source and made more wrong guesses. [Further experiments](https://pubmed.ncbi.nlm.nih.gov/43062333/) found that increased familiarity could prolong attempts to retrieve a word. [Brooks and colleagues](https://pubmed.ncbi.nlm.nih.gov/36997556/) found that even after generating an answer, people sometimes chose to revisit familiar material, especially at moderate confidence. These results give no universal confidence threshold.

5. **Recall directs attention.** In [an eye-tracking and fMRI study](https://pmc.ncbi.nlm.nih.gov/articles/PMC5689086/), people who retrieved an object subsequently looked toward other objects in its array. The retrieved object later became an especially useful reminder for the others. Hippocampal activity was associated with retrieval and frontoparietal activity with subsequent exploration. This is particularly relevant to the console example. The console can keep the episode in mind while attention moves to the music. This study measured exploration, not subjective curiosity.

6. **What you discover can change the next recollection.** [Curiosity during learning](https://pubmed.ncbi.nlm.nih.gov/25284006/) was associated with better immediate and next-day memory. But [experiments with interrupted videos](https://pubmed.ncbi.nlm.nih.gov/30012882/) found that surprising reminders could make memories vulnerable to details from other videos. A retrieved guess deserves a different status from something subsequently observed.

This is a synthesis of separate tasks. Most experiments prompted retrieval. Whether an unsolicited reminder leads all the way to a useful, self-generated question remains an open test for Serena. The studies do not establish a single biological update equation.

## What the saved Serena trials tell us

I reanalyzed the [sealed sensory pilot](SERENA_CUED_RECALL.md). Each partial cue had ten visible features. The full condition exposed the other two features of that same earlier input. Each condition started independently from the same learned state. The 270 task instances each had 32 private, balanced binary questions. Chance accuracy was 50%.

Suppose we could see the complete input for only five of the fifteen old experiences in each stream. I ranked that stream's partial cues by the read strength recorded before any questions. For each policy I used its chosen five full-cue forecasts and kept the partial-cue forecasts for the other ten. Uniform selection is its exact expected score. The outcome was measured across all 270 tasks.

| Which inputs receive the extra details? | Overall accuracy |
|---|---:|
| None | 51.24% |
| Five strongest signals | 51.53% |
| Five middle signals | 51.61% |
| Five chosen uniformly, expected | 51.81% |
| Five weakest signals | 52.29% |
| All fifteen | 52.95% |

Within the weakest third, the two extra features raised accuracy from 50.80% to 53.96%. Within the strongest third, accuracy rose from 51.84% to 52.71%. Favoring the weakest signals beat the random expectation by 0.57, 0.24 and 0.64 percentage points across the three runs. Across all 8,640 questions, complete cues fixed 463 answers and spoiled 315. Of the 270 tasks, 60 improved, 25 worsened and 185 kept the same score.

**Limits.** I chose the budget and comparison after the pilot. Serena made no inquiry decisions in these trials. A low signal here still came from a previously encountered input. A different test would be needed for unfamiliar or unlearnable inputs. The [read strength](serna/sensory_links.py) already controls how much retrieved weights influence predictions, so exposing missing features can change that influence directly. There are only three independent runs, with six streams sharing a writer per run. This result gives a baseline to beat. It cannot establish human-like curiosity or justify always pursuing the weakest association.

Reproduce the read-only analysis from the repository in WSL with the original pilot files.

```sh
.venv-gpu/bin/python -m serna.cue_value /mnt/d/Skynet-Training/serena-cue-recall-20261213
```

## The next test for Serena

The current [sensory read](serna/sensory_links.py) blends retrieved weights and gives one strength. It can indirectly change [inquiry rankings](serna/world_learner.py) through predictions and [estimates of learning value](serna/world_value.py). The [pilot](serna/cue_pilot.py) only called prediction. The [earlier inquiry policy](SERENA_INQUIRY.md) spent its entire budget in 3,887 of 3,888 cases. Whether to investigate and what to investigate need separate measurements.

- **Create competing experiences.** Let two events share a recognizable cue. Change which secondary details disambiguate them across unseen worlds. Include a clear memory, a misleading familiar cue, a genuinely new event and a source of irresolvable noise. Present ordinary observations without a recall prompt.
- **Give Serena a real choice.** Keep the first cue active. Let her revisit internal associations, inspect any visible source at a cost, or stop. Keep the same sources and prices across conditions. Include redundant, novel and unrelated observations. Reveal only the chosen reading. No task ID, correct episode, diagnostic-feature label or private question enters selection.
- **Train on consequences.** Keep competing predictions distinguishable long enough to choose a useful observation. Let the neural verifier estimate confidence in each prediction separately from familiarity. Let the inquiry policy learn which choices improve later predictions. During sleep, compare the effects of the writer's changes on subsequent independent observations, including damage to older knowledge. Keep evaluation questions outside this loop.
- **Test the association later.** After intervening experiences, show only the original cue. Use new probes and a changed presentation. Compare against disabled and shuffled recall, random exploration and the weak-signal rule at the same cost. Measure which details Serena chooses, when she stops, later accuracy and false recall. A stronger result would be seeking different details for the same cue depending on what she previously learned.

The central prediction is that giving Serena a different history should change **what she chooses to find out next** about the very same scene, and that choice should help her remember later.
