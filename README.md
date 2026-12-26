<h1 align="center">
  <img src="docs/res.png" width="360" alt="ResAdapt" /><br>
  <b><span style="font-family: Arial, Helvetica, sans-serif; font-size: 1.2em; background: -webkit-linear-gradient(135deg, #3498db, #fe82cf); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">ResAdapt</span></b><br>
  Adaptive Resolution for Efficient Multimodal Reasoning
</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2603.28610">
    <img src="https://img.shields.io/badge/arXiv-Paper-red?style=for-the-badge&logo=arxiv" alt="arXiv">
  </a>
  <a href="https://github.com/Xnhyacinth/ResAdapt">
    <img src="https://img.shields.io/github/stars/Xnhyacinth/ResAdapt?style=for-the-badge&logo=github&color=blue" alt="GitHub stars">
  </a>
  <a href="https://xnhyacinth.github.io/projects/ResAdapt">
    <img src="https://img.shields.io/badge/Project-Homepage-green?style=for-the-badge&logo=googlechrome" alt="Homepage">
  </a>
  <!-- <a href="">
    <img src="https://img.shields.io/badge/Dataset-HuggingFace-yellow?style=for-the-badge&logo=huggingface" alt="Dataset">
  </a>
  <a href="https://huggingface.co/models">
    <img src="https://img.shields.io/badge/Models-HuggingFace-orange?style=for-the-badge&logo=huggingface" alt="Models">
  </a> -->
</p>

**ResAdapt** is an **Input-side adaptation** framework designed to adaptively allocate visual budgets (such as spatial resolution or tokens) for Vision-Language Models (VLMs) and Video-LMs *before* encoding.

By coupling a lightweight **Allocator** with an unchanged MLLM backbone, ResAdapt dynamically determines the optimal resource allocation strategy to balance performance and computational efficiency. It converts sparse rollout feedback into a stable learning signal using **Cost-Aware Policy Optimization (CAPO)**.

## Highlights

- **Input-side Adaptation:** Reallocates visual budget before encoding, preserving the backbone's native token interface and compatibility with optimized inference engines (e.g., FlashAttention, vLLM).
- **Cost-Aware Policy Optimization (CAPO):** Formulates visual allocation as a contextual bandit, training the Allocator to optimize the efficiency-accuracy Pareto frontier.
- **Extreme Efficiency:** On Qwen2.5-VL at 128 frames, ResAdapt reaches a six-benchmark mean of **56.28** versus **55.85** for dense full-resolution input at **22.9%** token retention, while exceeding dense performance on VideoMME and VideoMMMU.
- **Long-context Video Reasoning:** Reinvesting spatial savings supports **128 frames** under a nominal 8-frame-equivalent visual budget, improving VideoMME accuracy by **17.9%** relative to dense 8-frame input.
- **Active Perception:** The learned policy exhibits open-loop active perception, concentrating visual budget on information-dense content without explicit saliency supervision.

## Vendored dependencies

The `verl` and `lmms-eval` trees are not tracked in this repository.

- `verl`: clone <https://github.com/volcengine/verl> at the `0.8.0.dev` baseline and apply the patches in `resadapt/verl_patches/`.
- `lmms-eval`: clone <https://github.com/EvolvingLMMs-Lab/lmms-eval> and check out commit `1516dba25ca9093c8f59e90a58ac29a45861a154` (2026-02-11). This upstream commit matches the evaluation task definitions used by this repository, including the Qwen3-VL Video-MME prompt template and scorer. No lmms-eval patch is required; `resadapt/scripts/eval.sh` reads the checkout from `LMMS_EVAL_DIR` (default: `<repo>/lmms-eval`) and verifies this commit.

```bash
git clone https://github.com/volcengine/verl.git
git clone https://github.com/EvolvingLMMs-Lab/lmms-eval.git
git -C lmms-eval checkout 1516dba25ca9093c8f59e90a58ac29a45861a154
```

Note: repository-specific lmms-eval model and task extensions from the earlier vendored copy are not part of this upstream commit.

To verify Video-MME prompt/scorer parity against the pre-cleanup vendored copy on CPU (no dataset downloads or GPU required):

```bash
python3 resadapt/scripts/check_videomme_consistency.py --lmms-eval-dir lmms-eval
```

## Installation

To set up the environment, run the following commands:

```bash
conda create -n resadapt python=3.12
conda activate resadapt
pip install -e ".[vllm]"
pip install "transformers<5.0"
pip install flash-attn --no-build-isolation
pip install rouge_score sympy num2words numpy==1.26.4 qwen_vl_utils
# For CUDA-enabled TorchCodec (replace cu128 with your CUDA version, e.g., cu118, cu121)
conda install "ffmpeg" -c conda-forge
pip install torchcodec --index-url=https://download.pytorch.org/whl/cu128
```

> **Note**: For training with Qwen3-VL models, it is recommended to use PyTorch 2.10 and `vllm==0.18.0` for optimal compatibility.

> **Latency protocol:** The latency and speedup results in the paper were measured on NVIDIA H100 GPUs with batch size 1, vLLM 0.8.1, and 200 runs after 5 warm-ups. The environment versions recommended above (e.g., `vllm==0.18.0` for Qwen3-VL training) and the evaluation scripts in this repository are not pinned to that historical timing environment, so absolute timings may differ; compare latency under the same serving configuration.

## Quick Start

The training process involves three main steps:

1. Saving the initial allocator weights.
2. Configuring the training script.
3. Launching the training.

### 1. Save the Allocator

Before starting the RL training, you need to initialize and save the allocator weights. We recommend using the `smol_v2` allocator which features an optimized configuration.

```bash
cd resadapt/allocator
python3 modeling_allocator_smol_v2.py
```

This will save the initialized allocator model to your configured path (e.g., `YOUR_WORKSPACE_PATH/models/allocator_smol_init`).
You can adjust the configuration in `smol_config.py` if necessary.

### 2. Configure the Main Script

Once the allocator is saved, update the allocator path in the main training script `resadapt/scripts/main.sh`.

Ensure that `ALLOCATOR_PATH` matches the directory where you saved the model in Step 1.
For example:

```bash
ALLOCATOR_PATH=YOUR_WORKSPACE_PATH/models/allocator_smol_init
```

### 3. Run Training

Use `run.sh` to configure the training parameters and launch the job. The training script supports configurable environment variables for adjusting paths and parameters.

Example execution from the repository root:

```bash
# Example: 7B model with smol allocator, FSDP2, 1 node
NNODES=1 \
NFRAMES=8 \
ALLOCATOR_PATH=YOUR_WORKSPACE_PATH/models/allocator_smol_init \
TRAIN_FILE=YOUR_WORKSPACE_PATH/data/train.parquet \
TEST_FILE=YOUR_WORKSPACE_PATH/data/test.parquet \
nohup bash resadapt/scripts/main.sh Qwen/Qwen2.5-VL-7B-Instruct scale > logs_run/train_7b.log 2>&1 &
```

**Key Environment Variables & Parameters:**

- `NNODES`: Number of nodes to use for distributed training (default: 1).
- `NFRAMES`: Number of frames for video inputs (default: 8).
- `ALLOCATOR_PATH`: Path to your initialized allocator weights.
- `TRAIN_FILE` / `TEST_FILE`: Paths to your training and validation parquet files.
- `Qwen/Qwen2.5-VL-7B-Instruct`: The backbone model path (first positional argument).
- `scale`: The configuration tag for multimodal data scaling (second positional argument).

Alternatively, you can use named arguments:

```bash
NNODES=4 \
NFRAMES=8 \
ALLOCATOR_PATH=YOUR_WORKSPACE_PATH/models/allocator_smol_init \
TRAIN_FILE=YOUR_WORKSPACE_PATH/data/train.parquet \
TEST_FILE=YOUR_WORKSPACE_PATH/data/test.parquet \
nohup bash resadapt/scripts/main.sh --model_path Qwen/Qwen2.5-VL-7B-Instruct --scale_data scale > logs_run/train_7b.log 2>&1 &
```

### Evaluation

You can evaluate your trained models using `resadapt/scripts/eval.sh` as shown in `run.sh`:

```bash
nohup bash resadapt/scripts/eval.sh Qwen/Qwen2.5-VL-7B-Instruct vllm_generate video_all 0 0 0 0 0 logs_eval fix0.5 > logs/eval.log 2>&1 &
```

## Repository Structure

- `examples/data_preprocess/`: Example scripts and documentation for preprocessing raw video datasets into the standardized Parquet format required for training.
- `resadapt/allocator/`: Contains the definitions, configurations, and initialization scripts for the lightweight resource allocator.
- `resadapt/reward_fn/`: Includes reward functions and advantage computations used during RL training (e.g., CAPO and temporal similarity regularizers).
- `resadapt/scripts/`: Main bash scripts for launching training (`main.sh`) and evaluation (`eval.sh`).
- `resadapt/eval/`: Offline evaluation scripts and utilities.
- `resadapt/verl_patches/`: Custom patches for the `verl` framework, including data parallel actors and FSDP workers.
- `run.sh`: High-level entry point showing example commands for training and evaluation.

## Citation

If you find ResAdapt useful, please cite:

```bibtex
@article{liao2026resadapt,
  title={ResAdapt: Adaptive Resolution for Efficient Multimodal Reasoning},
  author={Liao, Huanxuan and Jiang, Zhongtao and Hao, Yupu and Tan, Yuqiao and He, Shizhu and Wang, Ben and Zhao, Jun and Xu, Kun and Liu, Kang},
  journal={arXiv preprint arXiv:2603.28610},
  year={2026}
}
```

## Acknowledgments

This repository is built upon [verl](https://github.com/volcengine/verl) and [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval). We thank the authors for their great open-source contributions.
