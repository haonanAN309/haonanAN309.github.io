# Cosmos3-Nano 16B on one H100

**Training-free text-to-video, 3.01× faster.** Generating a five-second 720p video at 24 fps took **48.08 s** on average, down from **144.73 s**. I used NVIDIA’s released BF16 and FP8 checkpoints without fine-tuning or distillation.

**[Project website](https://haonanan309.github.io/cosmos3-h100/)** · [One-page PDF](summary.pdf) · [Offline report and videos](https://haonanan309.github.io/cosmos3-h100/cosmos3-h100.zip) · [Run on an H100](code/README.md#run-on-an-h100)

Watch seven synchronized video pairs online, or extract the offline report and open `index.html`. The baseline is on the left. Both sides use the same prompt and initial noise.

## End-to-end results

| Pipeline | What changed | Mean ± sample SD | Speedup |
|---|---|---:|---:|
| BF16 · 35 steps | NVIDIA’s Karras schedule, timed locally | 144.73 ± 0.54 s | 1.000× |
| Optimized · 35 steps | Compiled FP8 projections, FlashAttention-3, text caching, faster decoding and safety checks | 89.50 ± 0.22 s | 1.618× |
| Optimized · 24 steps | SageAttention for video and layer reuse on 7 steps | 48.08 ± 0.14 s | 3.010× |

All three versions ran on **48 matched inputs** (24 new prompts × 2 seeds). Two H100s processed independent requests. Each video used one GPU and each input stayed on the same card across versions.

One warm-up per configuration per GPU excluded model loading and initial compilation. Timing ran from noise transfer through safety checks, MP4 export and GPU synchronization. Speedup divides the baseline median by the candidate median using [unrounded timings](data/breakdown.csv).

## Did video quality hold up?

I designed the tests with coding agents, who implemented the variants and automated the runs. I reviewed both optimized versions against the same baseline clips in [96 blind comparisons](data/reviews.csv) with randomized sides.

At **24 steps**, I rated **41 pairs tied**, preferred the optimized clip in **4** and the baseline in **1**, and found **2** inconclusive. Both [courtyard clips](media/arch.mp4) show the requested olive tree. I preferred the baseline when the optimized [wind turbine blades](media/turbine.mp4) left ghost images.

## How the experiments shaped the design

**Make each step cheaper.** Denoising took 129.329 s in the baseline and accounted for **92.2% of the 96.65 s saved** per video. On 12 development inputs, moving FP8 to the video projections saved just 2.2 s per clip. Compiling the custom FP8 layer with `torch.compile` let input conversion and normalization share a GPU kernel. Mean latency fell from [127.18 s to 96.81 s](data/fp8-compile.csv).

**Reuse work across steps.** The baseline runs 36 layers twice per step, once for each of the positive and negative prompts. In the [24-step decoder](code/decoder.py), step 7 saves the output of layer 34 minus the output of layer 2. Step 8 adds that difference to its new layer 2 output and resumes at layer 35. Fewer steps and seven such skips cut layer executions from 2,520 to 1,280.

**Keep the whole clip in view.** The [staircase shot](media/stairs.mp4) jumped when attention covered only 11 of 31 time slices. It stayed continuous with reuse alone. I kept reuse and restored attention across all 31 slices.

**Stop at 24 steps.** A [22-step variant](data/decisions.csv) ran eight layers per branch on reuse steps, double the four at 24 steps. It saved just 0.91 s per clip. I preferred the baseline in 5 of 8 pairs at 22 steps and 2 of 8 at 24. A [14-step run](data/development-14.csv) reached 4× in development. I chose 24 steps as the fastest version I reviewed on all 48 held-out inputs.

## Reproduce the results

**Check saved results on CPU** with Python 3.10+ and the standard library. Run the commands from the folder containing `code/` and `data/`. If you cloned the personal website repository, run `cd cosmos3-h100` first. If you downloaded [code.zip](code.zip), open a terminal in the extracted folder.

```sh
python3 code/replay.py
python3 code/review_audit.py
python3 code/check_tables.py
python3 code/check_decisions.py
```

With NumPy installed, run `python3 code/check_tables.py --ci` to verify both bootstrap intervals.

**Generate videos on an H100** using the [setup guide](code/README.md#run-on-an-h100). The [runner](code/benchmark.py) supports the three configurations above, from a single matched input to all 144 timed videos. Earlier experiments include saved measurements for analysis.

<details>
<summary>Experiment files and rating definitions</summary>

| File | What you can check |
|---|---|
| [inputs.csv](data/inputs.csv) | The warm-up and 48 measured prompt–seed pairs in run order, with hashes for both token streams and initial noise |
| [fingerprints.csv](data/fingerprints.csv) | SHA-256 of the VAE input and original MP4 for each of the 144 measured videos |
| [timings.csv](code/timings.csv) | All 144 timed generations, including noise hashes, anonymized GPU labels, stage times and layer counts |
| [breakdown.csv](data/breakdown.csv) | Mean and standard deviation per stage, median latency ratios and confidence intervals |
| [reviews.csv](data/reviews.csv) | Both sets of 48 paired judgments, with the prompts, seeds and individual ratings where available |
| [decisions.csv](data/decisions.csv) | Three tests on the same eight development inputs, including time windows, two step schedules and a first-layer reuse rule |
| [compile-trace.csv](data/compile-trace.csv) | Counts and durations of kernel groups in separate Map35 and FC35 traces of step 5 on the positive branch |
| [profile.csv](data/profile.csv) | GPU kernel time by operation family and guidance branch at one profiled step |
| [development-reviews.csv](data/development-reviews.csv) | Preferences and noise or flicker ratings for the 24 local-attention pairs |
| [development-12.csv](data/development-12.csv) | Three paired 12-step runs including the gripper example |
| [fp8-compile.csv](data/fp8-compile.csv) | How FP8 projection selection and compilation changed latency on 12 matched development inputs |
| [development.csv](data/development.csv) | How the attention backend, step count and layer reuse changed latency across two batches of 24 matched inputs |
| [development-14.csv](data/development-14.csv) | Two timing experiments with a 14-step pipeline, each covering 48 inputs |
| [report.js](data/report.js) | The chart values, example video metadata and zero-based reuse indices used by the site |

In the review table, `ref` refers to the baseline and `cand` to the optimized clip. The overall verdict describes the optimized clip relative to the baseline. Each dimension records `ok`, `issue` or `unsure` when scored. The site displays an overall `Unsure` verdict as “Inconclusive.”

All 96 comparisons have an overall verdict. Detailed ratings cover prompt adherence, sharpness, noise or flicker, and motion or identity. All four were recorded for 35 of 48 pairs at 24 steps and 17 of 48 at 35 steps, including every clear preference and inconclusive result.

</details>

## Sources and licenses

[Model and library versions](code/README.md#run-on-an-h100) · [Inter (SIL Open Font License)](fonts/inter-LICENSE.txt) · [GitHub mark (Primer Octicons, MIT)](https://github.com/primer/octicons)
