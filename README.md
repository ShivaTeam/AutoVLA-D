# AutoVLA-D

**Learn a Trajectory-Geometric Condition from Reasoning for Autonomous Driving VLA**

![Paper: NeurIPS 2026](https://img.shields.io/badge/Paper-NeurIPS%202026-blue) [![arXiv](https://img.shields.io/badge/arXiv-2607.01658-red)](https://arxiv.org/abs/2611.12382) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Checkpoints-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/CapricornGuang2/AutoVLA-D-Brohan-Qwen3-VL-4B) [![License](https://img.shields.io/badge/License-Apache%202.0-green)](LICENSE)

> AutoVLA-D connects driving reasoning with trajectory geometry through a discrete action condition, *TrajCond*.
> A two-stage learning pipeline first teaches trajectory-action semantics, then predicts continuous trajectories conditioned on the learned actions and reasoning.

[Checkpoints](#checkpoints-and-ai-assisted-quick-start) · [AI Run](#ai-run-one-command-launch-and-tutorials) · [Paper vs. released Brohan](#reproducing-the-papers-brohan-setting)

## Overview

![Overview](assets/overview.png)

The released Diff-Brohan model represents local differential motions as action tokens, providing a trajectory-geometric condition for continuous trajectory prediction.

The same VLA model is trained in two supervised stages:

- **Stage 1: TrajCond semantics learning** — Predict driving reasoning and discrete action tokens from the front-view image, high-level intent, and ego history
- **Stage 2: TrajCond-conditioned planning** — Initialize from Stage 1 and generate discrete actions, driving reasoning, and the final continuous trajectory in the order `AT → CoT → PT`

At inference, AutoVLA-D generates the action condition and continuous trajectory in one autoregressive pass.

The project supports KMeans, KDisks, and per-axis 1D-Brohan action representations. The released Diff-Brohan setting uses 768 action tokens, with 256 tokens for each of `dx`, `dy`, and `dyaw`. NAVSIM trajectories consist of eight future poses over four seconds at 2 Hz.

## Release

- [x] [Hugging Face checkpoints and AI Run tutorials](#checkpoints-and-ai-assisted-quick-start)
- [x] KMeans, KDisks, and Brohan codebook construction
- [x] Configurable Data Engine with six two-stage dataset pipelines
- [x] LLaMA-Factory SFT and DeepSpeed configurations
- [x] GRPO reference — available at [Curious-VLA](https://github.com/Mashiroln/curious_vla)
- [x] Annotations and datasets — available at [Google Drive](https://drive.google.com/drive/folders/1T5kgpoeLcoKxoguCWJprfR3JP3WVrEt6?usp=sharing)

## Checkpoints and AI-assisted quick start

We release three standalone [Qwen3-VL-4B-Instruct checkpoints on Hugging Face](https://huggingface.co/CapricornGuang2/AutoVLA-D-Brohan-Qwen3-VL-4B), together with training, inference, scoring, and GRPO scripts.

> **Checkpoint availability.** Our company's commercial licensing requirements prevent us from releasing the exact checkpoint that achieved **92.0 PDMS** in the paper. We provide a closely matching alternative trained with **Diff-Brohan**. The released [GRPO step 240 checkpoint](https://huggingface.co/CapricornGuang2/AutoVLA-D-Brohan-Qwen3-VL-4B/tree/main/grpo-step240) reproduces **91.3979 PDMS** and **89.3490 EPDMS** on NAVTEST.

| Checkpoint | Generation order | PDMS | EPDMS |
|---|---|---:|---:|
| [SFT Stage 1](https://huggingface.co/CapricornGuang2/AutoVLA-D-Brohan-Qwen3-VL-4B/tree/main/sft-stage1) | CoT → AT | 88.3326 | 87.3091 |
| [SFT Stage 2](https://huggingface.co/CapricornGuang2/AutoVLA-D-Brohan-Qwen3-VL-4B/tree/main/sft-stage2) | AT → CoT → PT | 90.0523 | 87.6903 |
| [GRPO step 240](https://huggingface.co/CapricornGuang2/AutoVLA-D-Brohan-Qwen3-VL-4B/tree/main/grpo-step240) | AT → CoT → PT | **91.3979** | **89.3490** |

Scores are reported on a 0–100 scale across all 12,146 NAVTEST scenes, with invalid predictions counted as zero. PDMS is recomputed from the component scores as `NC × DAC × (5 × EP + 5 × TTC + 2 × HC) / 12`. EPDMS uses one-stage replay with adjacent-frame extended comfort (EC). See Section 6 of the guides below for the full scoring protocol.

### AI Run: one-command launch and tutorials

[English guide](https://huggingface.co/CapricornGuang2/AutoVLA-D-Brohan-Qwen3-VL-4B/blob/main/AutoVLA-D_AI_HANDOFF_EN.md) · [中文教程](https://huggingface.co/CapricornGuang2/AutoVLA-D-Brohan-Qwen3-VL-4B/blob/main/AutoVLA-D_AI_HANDOFF.md) · [Scripts and configs](https://huggingface.co/CapricornGuang2/AutoVLA-D-Brohan-Qwen3-VL-4B/tree/main/supplementary) · [Python environments](https://huggingface.co/CapricornGuang2/AutoVLA-D-Brohan-Qwen3-VL-4B/tree/main/supplementary/environments)

To run with an AI coding agent, give it either guide and the paths to your local NAVSIM resources. For example, paste the following request into your agent:

> Follow the [AutoVLA-D reproduction guide](https://huggingface.co/CapricornGuang2/AutoVLA-D-Brohan-Qwen3-VL-4B/blob/main/AutoVLA-D_AI_HANDOFF_EN.md). Inspect my environment, download `grpo-step240` and the supporting files, and run one Stage 2 smoke test. Verify the decoded trajectory before running full NAVTEST evaluation. Report PDMS, EPDMS, valid prediction count, and the output directory.

For a manual run, follow Sections 1–2 to download the model and set up the environment, paths, and test prompts. Supply NAVSIM data, maps, and metric caches locally. With the SFT environment active and `MODEL` pointing to `grpo-step240`, launch a single prediction:

```bash
STAGE=2 RUN="$WORK/smoke-$(date +%Y%m%d-%H%M%S)" python "$KIT/autovlad_run.py" smoke
```

For full evaluation, configure `SCORE_CONFIG` as described in Section 4 and run `eval` with a fresh `RUN` directory. Sections 3 and 5 cover two-stage SFT and three rounds of GRPO, respectively.

### Reproducing the paper's Brohan setting

The released checkpoints and the paper use different trajectory representations:

| Setting | Values encoded at each future step | Per-axis bounds |
|---|---|---|
| **Diff-Brohan** (released checkpoints and default builder) | Local motion increments `(dx, dy, dyaw)` relative to the preceding pose | Observed minimum and maximum |
| **Absolute Brohan** (paper) | Absolute pose `(x, y, yaw)` in the initial ego frame | `min = Q1` (1st percentile), `max = Q99` (99th percentile) |

To reproduce the paper's Brohan setting, fit the normalization bounds on the training set **separately for each absolute pose axis**. Normalize using the 1st and 99th percentiles before quantization. Use the same bounds for encoding and decoding. Decode each pose directly in the initial ego frame without integrating successive deltas.

The default `--method brohan` command below builds **Diff-Brohan**. Reproducing the absolute variant requires changing the codebook builder and the action encoder and decoder, regenerating the action labels, and retraining. Keep the released checkpoints paired with their original codebooks and trajectory statistics.

## Codebooks and Data Engine

The `codebook/` directory contains motion extraction and codebook construction for all three action representations:

```bash
python codebook/build_codebook_from_gt.py --method brohan --size 768
python codebook/build_codebook_from_gt.py --method kmeans --size 768
python codebook/build_codebook_from_gt.py --method kdisks --size 768
```

`--size` specifies the total number of action tokens. The Diff-Brohan builder uses inclusive min/max grids. Each build also saves `action_variances.json` beside the codebook.

The default `trajectory.pkl` contains BON-optimized trajectories. If you need the original trajectories instead, replace `trajectory.pkl` with `trajectory-gt.pkl`.

See the full [codebook documentation](codebook/README.md).

The `data_engine/` directory extends the configurable architecture of [DriveTeach-VLA](https://github.com/ShivaTeam/DriveTeach-VLA) to construct AutoVLA-D training datasets:

- **Extract** — NAVSIM raw data → structured intermediate representation (SampleIR)
- **Enrich** — Pluggable enricher chain: image path substitution, CoT merging, action encoding, error filtering, and trajectory normalization
- **Render** — Two-stage PromptBuilders produce LLaMA-Factory-compatible training data

Six built-in pipelines:

| Representation | Stage 1 pipeline | Stage 2 pipeline | Actions per future step |
|----------------|------------------|------------------|-------------------------|
| KMeans | [navsim_kmeans_stage1](data_engine/configs/pipelines/navsim_kmeans_stage1.yaml) | [navsim_kmeans_stage2](data_engine/configs/pipelines/navsim_kmeans_stage2.yaml) | One joint token |
| KDisks | [navsim_kdisks_stage1](data_engine/configs/pipelines/navsim_kdisks_stage1.yaml) | [navsim_kdisks_stage2](data_engine/configs/pipelines/navsim_kdisks_stage2.yaml) | One joint token |
| Brohan | [navsim_brohan_stage1](data_engine/configs/pipelines/navsim_brohan_stage1.yaml) | [navsim_brohan_stage2](data_engine/configs/pipelines/navsim_brohan_stage2.yaml) | Three per-axis tokens |

Both stages encode NAVSIM original future poses into action tokens and use the same external CoT annotations: `critical_objects`, `meta_behaviour`, and `explanation`.

Configure the NAVSIM paths in `data_engine/configs/datasets/navsim.yaml` and the CoT, codebook, and image paths in the selected pipeline before running:

```bash
pip install -r data_engine/requirements.txt
# Install NAVSIM v2 following its official instructions.
python data_engine/main.py --config data_engine/configs/pipelines/navsim_brohan_stage1.yaml --check-config
python data_engine/main.py --config data_engine/configs/pipelines/navsim_brohan_stage1.yaml --num-workers 8
python data_engine/main.py --config data_engine/configs/pipelines/navsim_brohan_stage2.yaml --num-workers 8
```

Each pipeline independently filters the worst action reconstructions, controlled by `drop_fraction` (default: `0.01`; set to `0` to disable). Datasets are saved as ShareGPT JSON arrays under `data_engine/output/`.

See the full [data engine documentation](data_engine/README.md), [configuration guide](data_engine/docs/CONFIG.md), and [path reference](data_engine/docs/PATHS.md).

## Training

The `sft/` directory contains the two-stage SFT configurations for LLaMA-Factory. The default model is Qwen3-VL-4B, with full SFT for three epochs per stage, a learning rate of `4e-5`, and 16 GPUs with two samples per GPU and accumulation 1, giving a global batch size of 32.

Before SFT, add the action vocabulary and four special tokens (`<thinking>`, `</thinking>`, `<answer>`, `</answer>`), then save the model, tokenizer, and multimodal processor. `--num-action-tokens` counts only action tokens:

```bash
python sft/extend_action_vocab.py \
  --base-model /path/to/Qwen3-VL-4B-Instruct \
  --output-dir models/Qwen3-VL-4B-Instruct-768action \
  --num-action-tokens 768

FORCE_TORCHRUN=1 NPROC_PER_NODE=16 llamafactory-cli train sft/configs/navsim_brohan_stage1.yaml
FORCE_TORCHRUN=1 NPROC_PER_NODE=16 llamafactory-cli train sft/configs/navsim_brohan_stage2.yaml
```

The six training YAMLs use official LLaMA-Factory fields, the `qwen3_vl` template, and a flat configuration format. Stage 1 loads the expanded base model; Stage 2 loads the Stage-1 checkpoint. Training uses the [DeepSpeed ZeRO-2 configuration](deepspeed/ds_z2_config.json). See the SFT guide for template selection and training configuration.

Reinforcement fine-tuning follows [Curious-VLA](https://github.com/Mashiroln/curious_vla). For our three-round run, see Section 5 of the [AI Run guide](https://huggingface.co/CapricornGuang2/AutoVLA-D-Brohan-Qwen3-VL-4B/blob/main/AutoVLA-D_AI_HANDOFF_EN.md). For the upstream approach, use its [GRPO workflow](https://github.com/Mashiroln/curious_vla/blob/main/docs/train_grpo.md) with the Stage-2 checkpoint, adapting the rollout prompts and reward trajectory parser to `AT → CoT → PT`.

See the full [SFT documentation](sft/README.md).

## Acknowledgements

This project is built upon [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [NAVSIM](https://github.com/autonomousvision/navsim), [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory), and [DriveTeach-VLA](https://github.com/ShivaTeam/DriveTeach-VLA).

Reinforcement learning design follows [Curious-VLA](https://github.com/Mashiroln/curious_vla).

We thank the open-source community for their contributions.

## License

This project is licensed under the [Apache 2.0 License](LICENSE).
