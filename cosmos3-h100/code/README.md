# Cosmos3-Nano inference code and measurements

[Project website and paired videos](https://haonanan309.github.io/cosmos3-h100/) · [One-page PDF](https://haonanan309.github.io/cosmos3-h100/summary.pdf)

This package runs three **training-free text-to-video** configurations on a single H100. For the same five-second 720p output, the 35-step BF16 baseline averaged **144.73 s** and the 24-step version averaged **48.08 s**. The ratio of median times was **3.010×**.

- **Check the published numbers** with the four CPU commands below. No weights or GPU are needed.
- **Generate the videos** using the [H100 setup](#run-on-an-h100). Start with [one matched prompt and seed](#3-try-one-matched-input), then run the full benchmark.
- **Read the implementation** in [the step-by-step guide](#follow-one-video-through-the-code). The three run IDs below match [recipes.json](recipes.json).

## Recompute the timing and review results

Open a terminal in the directory containing `code/` and `data/`. These commands use only the Python 3.10+ standard library.

```sh
python3 code/replay.py
python3 code/review_audit.py
python3 code/check_tables.py
python3 code/check_decisions.py
```

[replay.py](replay.py) matches the initial noise, prompt and GPU for each input, checks the actual execution counts and recomputes the timing tables. [review_audit.py](review_audit.py) links the 96 comparisons to those same inputs and counts preferences and new defects. [check_tables.py](check_tables.py) checks the chart data, the seven illustrated cases and the development numbers against their source tables. Add `--ci` to `check_tables.py` to verify the 10,000 bootstrap samples with NumPy.

| Run ID | Pipeline | Mean ± sample SD | Median | Speedup | 95% bootstrap interval |
|---|---|---:|---:|---:|---:|
| B35 | BF16 baseline, 35 steps | 144.731 ± 0.539 s | 144.728 s | 1.0000× | — |
| AK35fa | Optimized, 35 steps | 89.497 ± 0.219 s | 89.464 s | 1.6177× | 1.6158–1.6195× |
| Full24E2 | Optimized, 24 steps | 48.081 ± 0.144 s | 48.082 s | 3.0100× | 3.0056–3.0136× |

[check_decisions.py](check_decisions.py) reconstructs the three follow-up tests on eight difficult development inputs. The window experiment includes targeted frame checks on the staircase and coin clips. The schedule comparison records my preference against a shared baseline. The gate experiment counts how often each guidance branch reused the prior update.

The 25.9 GiB BF16 copy covers seven linear weights in each of the 36 layers on both the text and video paths. Per layer and path, the element count is `2 × 4096² + 2 × 4096 × 1024 + 3 × 4096 × 12288`. Multiply by 36 layers, two paths and two bytes per element to get the size of the copy. The weights are dequantized once from the FP8 checkpoint.

In [compile-trace.csv](../data/compile-trace.csv), Map35 and FC35 are separate step-5 diagnostics on different H100s. Each row describes kernel launches for one name or a group of remaining kernels. The timing comparison that isolates compilation uses FE35 and FC35 on matched inputs in [fp8-compile.csv](../data/fp8-compile.csv).

## Follow one video through the code

1. **Select a configuration.** [recipes.json](recipes.json) records the settings for each run ID. The baseline uses the BF16 checkpoint and 35 UniPC steps. The optimized versions use NVIDIA’s FP8 checkpoint and calibration. Every step combines predictions from the positive and negative prompts with a guidance scale of 6.
2. **Cache the fixed text.** [video_kv.py](video_kv.py) saves each layer’s text keys and values on the first pass through each prompt. Text attention only reads the text prefix, so later passes can reuse these tensors as the video changes. The GPU benchmark used `torch.compile` on the video-layer function shared across the 36 layers.
3. **Choose matrix precision by step.** [fp8.py](fp8.py) prepares a BF16 copy of the FP8 weights using the saved scales. The first and last three steps use this copy with BF16 activations. In the middle steps, four attention projections and three feed-forward matrices per video layer use FP8 weights and activations. The text path keeps BF16 activations.
4. **Decide which layers to execute.** [decoder.py](decoder.py) contains the loops for both optimized configurations. AK35fa runs every layer using FlashAttention-3 for text and video. Full24E2 keeps FlashAttention-3 for text and uses dense SageAttention for video, so each video token can still attend across all 31 time slices.

### Example from steps 7 and 8

The site numbers steps and layers from 1. The code uses zero-based indices. At step 7 the decoder saves the output of layer 34 minus the output of layer 2, separately for each guidance branch. At step 8 it computes a new input through layer 2, adds the saved change in FP32 and converts the result back to BF16 before running layers 35 and 36.

The seven reuse steps have indices `7, 9, 11, 13, 15, 17, 19` in [recipes.json](recipes.json). The final schedule runs 17 full steps and 7 partial steps per branch, yielding 2 × (17 × 36 + 7 × 4) = 1,280 video layer executions. The baseline and AK35fa each execute 2 × 35 × 36 = 2,520.

## Read the measurements

For each of the 24 held-out prompts, GPU A processed one seed and GPU B processed the other. Each video ran on one H100. A ran B35, Full24E2 and AK35fa in that order. B ran them in reverse. Each configuration loaded the model in a fresh process and ran one warm-up on each GPU before its 24 timed requests.

The timer starts just before transferring prepared noise to the GPU. It includes safety checks and ends after MP4 export and CUDA synchronization. A request generates 121 frames at 1280 × 720 and exports the first 120 at 24 fps. In [timings.csv](timings.csv), `text_s` includes all work before latent preparation and `other_s` covers the time outside the named stages.

Speedup divides the baseline median by the candidate median. Individual speedups for the 24-step pipeline ranged from 2.99× to 3.04× across the 48 pairs. To estimate variation across prompts, the script draws 10,000 bootstrap samples with seed `20261217`, resampling prompts within each of six scene categories and keeping both seeds and paired timings together.

In the separate [FP8 development comparison](../data/fp8-compile.csv), `Stock35` uses the original selection of projections, `Map35` moves W8A8 to the video projections, and `FE35` and `FC35` run the custom implementation in eager and compiled mode respectively. Times are in seconds.

## Run the CPU tests

```sh
python3 code/test_core.py
python3 code/check_kv.py
python3 code/test_attention.py
python3 code/inputs.py
```

The first test checks the decoder schedule, both precision modes and handling of inconsistent timing records. It requires a PyTorch build with CPU FP8 scaled matrix multiplication. The second uses the Diffusers revision below to check that caching the text features preserves both text and video outputs on a tiny randomly initialized decoder. The attention test checks grouped-query attention and the compiled route on CPU. The input test regenerates the 49 original noise tensors one at a time, including the warm-up. These tests run locally without downloading weights.

## Run on an H100

The benchmark used [NVIDIA Cosmos](https://github.com/NVIDIA/cosmos/tree/007eeb0961ae613ab2e1c9736bcada22cf86c94f) with [Cosmos3-Nano](https://huggingface.co/nvidia/Cosmos3-Nano/tree/2cb71cf6eccc2a8146b1fe1de958835cdb6266d1) and [Cosmos3-Nano-FP8](https://huggingface.co/nvidia/Cosmos3-Nano-FP8/tree/9d45b0910219989a76c56aae82a08007bc1b597e). These upstream artifacts specify [OpenMDW 1.1](https://openmdw.ai/license/1-1/). [Hugging Face Diffusers](https://github.com/huggingface/diffusers/tree/40992e4044186e292c46c3e4a4c9350d51e1b99e) and [SageAttention](https://github.com/thu-ml/SageAttention/tree/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5) specify Apache-2.0. The [FlashAttention-3 build](https://huggingface.co/kernels-community/flash-attn3/tree/acb0f42e6901d3e9effa8a83bd32bc2bf0cfdfc2) came from the Hugging Face kernels community.

### 1. Prepare the environment

Run the commands from the folder containing `code/` and `data/`. Use a dedicated checkout and an allocated H100 80 GB. The measured environment was Linux x86-64, Python 3.13.18, CUDA toolkit 13.0.3, PyTorch 2.14.1+cu130 and Triton 3.8.0. [requirements.txt](requirements.txt) pins the main packages. Install a compatible NVIDIA driver, the CUDA compiler, a C++20 compiler, Git and patch before building. The two OpenCV commands follow the headless setup in the pinned NVIDIA installer.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1+cu130 torchvision==0.29.1+cu130
python -m pip install -r code/requirements.txt
python -m pip uninstall -y opencv-python
python -m pip install opencv-python-headless==5.0.0.93
mkdir -p vendor
git clone --filter=blob:none https://github.com/NVIDIA/cosmos.git vendor/cosmos
git -C vendor/cosmos checkout 007eeb0961ae613ab2e1c9736bcada22cf86c94f
git clone --filter=blob:none https://github.com/thu-ml/SageAttention.git vendor/SageAttention
git -C vendor/SageAttention checkout eed55afe8c3213a2e32a7d6aec150fd79d6e49f5
```

`pip check` may report that `cosmos-guardrail` and `retinaface-py` require `opencv-python`. The headless package supplies the same `cv2` module under a different package name. Keep only the headless package for this setup.

Build the SM90 extensions for Full24E2. The supplied [patch](sm90a.patch) limits the build to the target GPU architecture and adjusts the compiler flags. Set `CUDA_HOME` to your CUDA 13 installation. In Bash, the following commands infer it from `nvcc` on the current path.

```bash
export CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")"
export TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=3 EXT_PARALLEL=1
export CXX_APPEND_FLAGS="-I$CUDA_HOME/include/cccl" NVCC_APPEND_FLAGS="-I$CUDA_HOME/include/cccl"
(
  set -e
  cd vendor/SageAttention
  patch -p1 < ../../code/sm90a.patch
  python setup.py build_ext --inplace
)
export PYTHONPATH="$PWD/vendor/SageAttention"
```

### 2. Prepare and check input files

Sign in with `hf auth login` before running this block. Your account needs access to the checkpoints and [Cosmos Guardrail](https://huggingface.co/nvidia/Cosmos-1.0-Guardrail). Keep credentials outside the project. Allow about 60 GB for the models, plus caches and outputs.

Start with empty `models/hub` and `models/offline-runtime` directories or let the commands create them. On shared servers, NLTK can reject text data that other users can modify. Set `umask 077` **before downloading** to keep new files private. The parentheses limit the settings to this setup step.

```bash
(
  set -e
  umask 077
  export HF_HUB_CACHE="$PWD/models/hub"
  unset HF_HUB_OFFLINE
  python code/assets.py --models models --fetch
  python -c 'from kernels import get_kernel; get_kernel("kernels-community/flash-attn3", revision="acb0f42e6901d3e9effa8a83bd32bc2bf0cfdfc2")'
  export HF_HUB_OFFLINE=1 HF_HOME="$PWD/models/offline-runtime"
  CUDA_VISIBLE_DEVICES="" python code/inputs.py --models models --cosmos vendor/cosmos --check-blocklist
)
```

[assets.py](assets.py) downloads and verifies both checkpoints and checks the Guardrail revisions. Omit `--fetch` to verify existing files. The FA3 download runs on the H100. The final command checks the Guardrail blocklist on the D1 warm-up prompt using only the CPU. If NLTK reports a permissions error, repeat this step with fresh private cache directories. Changing the mask leaves existing permissions unchanged.

The same command verifies the pinned Diffusers sources, initial noise, positive and negative token hashes, and UniPC schedules. It reads the official negative prompt from the Cosmos checkout and disables duration and resolution templates. See [reference.json](reference.json) for the configuration and model hashes.

### 3. Try one matched input

Expose one allocated GPU to the process. The input panels A and B identify the two groups of seeds, independent of local device numbering. Use a new output directory for each run. The runner always generates the D1 warm-up first and leaves it out of the timing table.

```bash
set -e
export HF_HUB_CACHE="$PWD/models/hub" HF_HOME="$PWD/models/offline-runtime" HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/vendor/SageAttention"
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false TORCHINDUCTOR_COMPILE_THREADS=3
for tag in B35 Full24E2 AK35fa; do
  python code/benchmark.py --models models --cosmos vendor/cosmos --panel A --case F03 --tag "$tag" --out "outputs/test/$tag"
done
python code/compare.py outputs/test/{B35,Full24E2,AK35fa}
```

**To reproduce the turbine example in the report**, use `--panel B --case F03` (seed `1702370469`) for all three configurations and choose fresh output directories. Panel A uses the same prompt with seed `1698353216`. This single case checks the generation workflow. The reported speedup uses all 48 matched inputs.

The three MP4s with `F03` in their names show the same wind turbine prompt and initial noise. [compare.py](compare.py) validates the input IDs, counts, stage totals and generated files. It reports exact matches to the recorded VAE inputs and original encoded videos separately. The files under `media/` are synchronized side-by-side examples and have their own encoding. Timing varies even when the bytes match. If the output differs, watch the paired clips before assessing quality.

In a separate F03 check across both seeds, all four optimized MP4s matched the archived files byte for byte. The BF16 baseline matched immediately on panel A. On panel B (seed `1702370469`), the VAE input and MP4 differed on the first run and matched exactly after a fresh process restart on the same GPU. The 48-input benchmark excludes these six checks and the retry.

### 4. Repeat the full benchmark

In the same shell, run both panels in the order below. The original experiment ran one panel on each of two H100s. A single H100 can run both panels sequentially. Keep all three configurations of a panel on the same physical card. Each command creates one fresh process, performs one warm-up, then times 24 requests. The six runs generate 144 measured videos.

```bash
set -e
for panel in A B; do
  order=(B35 Full24E2 AK35fa)
  if [[ $panel == B ]]; then order=(AK35fa Full24E2 B35); fi
  for tag in "${order[@]}"; do
    python code/benchmark.py --models models --cosmos vendor/cosmos --panel "$panel" --tag "$tag" --out "outputs/full/$panel-$tag"
  done
done
python code/compare.py --ci outputs/full/{A,B}-{B35,Full24E2,AK35fa}
```

[benchmark.py](benchmark.py) loads the pipeline and sets up the timer. [runtime.py](runtime.py) connects the decoder to both guidance branches. [attention.py](attention.py) runs the attention probes before warm-up. [engineering.py](engineering.py), [fast_vae.py](fast_vae.py) and [fast_io.py](fast_io.py) implement latent preparation, VAE execution, safety checks and MP4 export. The timer includes a copy of the input to the VAE on every configuration. Hashing the copy and reading the output file happen after timing.

The runner covers the three final configurations. The earlier 12-step, 14-step, local-attention and profiling experiments have tables for recomputing their reported results. The 96 judgments describe my original visual comparisons. A new visual evaluation requires watching the newly generated pairs.
