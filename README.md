# Evo-1: Lightweight Vision-Language-Action Model with Preserved Semantic Alignment [CVPR 2026]

[![📄 Paper](https://img.shields.io/badge/arXiv-Paper-red)](https://arxiv.org/abs/2511.04555)  
[![🤗 HuggingFace Models](https://img.shields.io/badge/HuggingFace-Evo1_MetaWorld_Model-yellow)](https://huggingface.co/MINT-SJTU/Evo1_MetaWorld/tree/main)  
[![🤗 HuggingFace Models](https://img.shields.io/badge/HuggingFace-Evo1_LIBERO_Model-yellow)](https://huggingface.co/MINT-SJTU/Evo1_LIBERO/tree/main) 
[![📦 Dataset](https://img.shields.io/badge/HuggingFace-Dataset_MetaWorld-orange)](https://huggingface.co/datasets/MINT-SJTU/Evo1_MetaWorld_Dataset/tree/main)  
[![🌍 Website](https://img.shields.io/badge/Github-Website-green)](https://mint-sjtu.github.io/Evo-1.io/)  

> **Intel GPU inference — `evo1-xpu` branch.** This branch adds PyTorch XPU inference, device selection, and optional `torch.compile` acceleration, contributed by the Intel team in [PR #44](https://github.com/MINT-SJTU/Evo-1/pull/44). Start with the [Intel GPU quick start](#run-on-intel-gpu-xpu).

## 📰 News  
- 🗓️ **2026-12-09** — Thanks to the **Intel team** for contributing Intel GPU support! Evo-1 now supports inference on Intel GPUs through the PyTorch XPU backend. See the [`evo1-xpu` branch](https://github.com/MINT-SJTU/Evo-1/tree/evo1-xpu) and [setup and usage guide](https://github.com/MINT-SJTU/Evo-1/tree/evo1-xpu#run-on-intel-gpu-xpu).
- 🗓️ **2026-08-05** — Evo-1 is now supported in the **official [RLinf](https://github.com/RLinf/RLinf) framework** 🔥: full-parameter SFT and GRPO fine-tuning on the LIBERO simulator ([doc](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/evo1.html)).
- 🗓️ **2026-07-21** — Released RoboTwin evaluation (Evo-1 policy plugin + 50 bimanual tasks). See [RoboTwin benchmark](#-robotwin-benchmark) part.
- 🗓️ **2026-07-20** — Release LIBERO-plus benchmark evaluation scripts and results. See [LIBERO-plus benchmark](#-libero-plus-benchmark) part.
- 🗓️ **2026-07-05** — Evo-1 has been added to the **official [LeRobot](https://github.com/huggingface/lerobot) framework** 🎉🎉.
- 🗓️ **2026-06-07** — Evo-1 received the 🎖️ Efficient CVPR Badge 🎖️.
- 🗓️ **2026-04-10** — Updated the `evo1-flash` branch: faster training with reduced GPU memory usage.
- 🗓️ **2026-04-10** — Updated the `evo1-lerobot` branch: Evo-1 is now fully integrated into the LeRobot framework.
- 🗓️ **2026-04-08** — Evo-1 is now fully integrated into the LeRobot framework!
- 🗓️ **2026-04-08** — We released Evo-1 Docker support for Jetson (https://huggingface.co/datasets/MINT-SJTU/Evo-1_JetsonOrin).
- 🗓️ **2026-02-20** — Evo-1 is accepted by CVPR 2026 🎉🎉
- 🗓️ **2025-12-15** — Added Evo-1 inference code in Aloha dual arm (Implemented by community user @meijie-jesse)
- 🗓️ **2025-11-15** — Added Evo-1 inference in the LeRobot framework for SO100/SO101
- 🗓️ **2025-11-10** — Released inference script in xarm6
- 🗓️ **2025-11-06** — Released Meta-World & LIBERO evaluation scripts  
- 🗓️ **2025-11-06** — Uploaded model weights to HuggingFace  
- 🗓️ **2025-11-06** — Released official code  


## ✅ To-Do List  

- ✅ Release inference script in xarm6 
- ✅ Update `evo1-flash` branch (faster training + reduced GPU memory usage)
- ✅ Update `evo1-lerobot` branch (fully integrated Evo-1 into the LeRobot framework)
- ✅ Release instructions for deploying Evo-1 on Jetson Orin (https://huggingface.co/datasets/MINT-SJTU/Evo-1_JetsonOrin)
- ✅ Release RoboTwin evaluation script
- ✅ Release results of all 50 RoboTwin tasks


## ⚙️ Installation

**Intel GPU users:** follow the complete [XPU quick start](#run-on-intel-gpu-xpu) below. The following installation is for CUDA.

Prepare the environment for Evo-1 on CUDA:

```bash
# Clone this repo
git clone --branch evo1-xpu https://github.com/MINT-SJTU/Evo-1.git

cd Evo-1/

# Create a Conda environment
conda create -n Evo1 python=3.10 -y

conda activate Evo1

# Install requirements
cd Evo_1

pip install -r requirements.txt

# You may need to reduce MAX_JOBS to suit your computer
# (!!! This is a critical step — skipping it may cause lower success rate or unstable robot motion !!!)
MAX_JOBS=64 pip install -v flash-attn --no-build-isolation
```

### Run on Intel GPU (XPU)

This branch runs the existing Evo-1 checkpoints on Intel GPUs through PyTorch's XPU backend. It adds device selection, an inference-server CLI, and optional compilation of the vision encoder, language model, and action sampler. Model architecture and training objectives are unchanged.

#### 1. Prepare an Intel GPU machine and clone this branch

The commands below use a Linux shell and Conda. Install the GPU driver for your supported Intel GPU by following the [PyTorch Intel GPU setup guide](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html) first. The contributor validated inference on an Intel Arc B580 (11.6 GB) with Python 3.12; other hardware and driver combinations need their own validation.

```bash
git clone --branch evo1-xpu https://github.com/MINT-SJTU/Evo-1.git
cd Evo-1

conda create -n Evo1_XPU python=3.12 -y
conda activate Evo1_XPU
```

If you already have a clean checkout, use `git fetch origin` followed by `git switch evo1-xpu` instead of cloning again. **Keep the working directory at the repository root (`Evo-1/`) throughout steps 2–5.**

#### 2. Install the XPU inference dependencies

Use a fresh environment and the XPU requirements, which omit the CUDA-pinned PyTorch and training-only dependencies. FlashAttention is not required for this path; the model uses standard attention when it is absent.

```bash
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu
python -m pip install -r Evo_1/requirements-xpu.txt
python -m pip install "huggingface_hub[cli]>=0.34,<1.0"
python -m pip check
```

The Hugging Face Hub version range provides the `hf` download command while keeping compatibility with this branch's `transformers==4.39.0`.

Verify that PyTorch can see the Intel GPU before loading a checkpoint:

```bash
python - <<'PY'
import torch
print("PyTorch:", torch.__version__)
assert hasattr(torch, "xpu") and torch.xpu.is_available(), "XPU unavailable: check the GPU driver and PyTorch installation"
print("Intel GPU:", torch.xpu.get_device_name(0))
PY
```

#### 3. Download a checkpoint

This example uses the Meta-World checkpoint:

```bash
hf download MINT-SJTU/Evo1_MetaWorld --local-dir checkpoints/Evo1_MetaWorld
```

The checkpoint directory must contain `config.json`, `norm_stats.json`, and `mp_rank_00_model_states.pt`. The first model load also downloads the InternVL backbone and tokenizer referenced by the checkpoint, so allow network access and disk space for both downloads.

#### 4. Start the inference server

Start with eager inference (without compilation):

```bash
PYTHONPATH=Evo_1 python Evo_1/scripts/Evo1_server.py \
    --ckpt-dir checkpoints/Evo1_MetaWorld \
    --device xpu \
    --arm-key metaworld_robot --dataset-key metaworld_dataset \
    --host 127.0.0.1 --port 9000
```

The server should report `Model running on xpu` and listen at `ws://127.0.0.1:9000`. Keep this terminal running and connect an evaluation or robot client to receive actions; starting the server alone does not run an evaluation.

For another checkpoint, change `--ckpt-dir`, `--arm-key`, and `--dataset-key` to match its `norm_stats.json`. Older checkpoints, including the published Meta-World checkpoint, store state/action statistics directly under the arm key; the server accepts that layout and ignores the dataset key in that case. The Meta-World keys above are checkpoint-specific. For clients on another machine, bind with `--host 0.0.0.0` and point the client at `ws://<server-ip>:9000`.

#### 5. Optional: enable compilation

Stop the eager server before starting this command on the same port:

```bash
PYTHONPATH=Evo_1 python Evo_1/scripts/Evo1_server.py \
    --ckpt-dir checkpoints/Evo1_MetaWorld \
    --device xpu \
    --arm-key metaworld_robot --dataset-key metaworld_dataset \
    --host 127.0.0.1 --port 9000 \
    --compile --head-dtype bfloat16
```

The first inference request triggers compilation and can take substantially longer. Compilation and the BF16 action-head cast are opt-in; if compilation fails, restart with the eager command. Use `PYTHONPATH=Evo_1 python Evo_1/scripts/Evo1_server.py --help` to see all server options, including `--num-inference-timesteps` and `--compile-mode`.

#### 6. Connect a Meta-World client

Open a second terminal and prepare a separate simulator environment:

```bash
conda create -n Evo1_MetaWorld python=3.10 -y
conda activate Evo1_MetaWorld
python -m pip install mujoco metaworld websockets opencv-python packaging
cd /path/to/Evo-1/MetaWorld_evaluation
```

Replace `/path/to/Evo-1` with your checkout path. In [mt50_evo1_client_prompt.py](MetaWorld_evaluation/mt50_evo1_client_prompt.py), set `SERVER_URL` to `ws://127.0.0.1:9000` (or your server's address), select `TARGET_LEVEL` and `EPISODES`, and set `SHOW_WINDOW = False` for a headless machine. Then run from `MetaWorld_evaluation/`, where the client reads `tasks.jsonl` and `mt50_order.json`:

```bash
python mt50_evo1_client_prompt.py
```

The simulator has its own rendering and system-library requirements; an XPU inference server does not make every simulator or robot dependency XPU-compatible. For other clients, see the benchmark sections below and use the matching checkpoint and normalization keys.

#### Scope and validation

- Device selection prefers CUDA, then XPU, then CPU when resolved automatically. Use `--device xpu` explicitly for Intel GPU deployment; `--device auto`, `--device cuda:0`, and `--device cpu` are also accepted. CPU is a fallback, not the intended accelerated deployment.
- The Intel contributor reported eager and compiled inference on Arc B580, numerical comparisons with a CPU reference, and a Meta-World client smoke run. See [PR #44](https://github.com/MINT-SJTU/Evo-1/pull/44) for exact environments and results. Closed-loop benchmark success rates were not re-run, so these checks do not establish benchmark parity across backends.
- Only inference has been checked on XPU. Training still targets CUDA (DeepSpeed and FlashAttention). Existing training instructions below describe that CUDA workflow.

----

## 🧪 Simulation Benchmark

### 💡 Tips
**In downstream tasks, the client script needs to be processed according to different task configurations.** Because the client executes states or actions in the absolute/original action space, while the actions sent by the server are in the relative action space. 
Therefore, if the benchmark evaluation uses absolute actions, an additional logic is required in the client script: **convert the relative actions returned by the model back to absolute actions through accumulation**. If the evaluation uses relative actions, no modification is needed.

### 🧪 Meta-World Benchmark

#### 1️⃣ Prepare the environment for Meta-World

```bash
conda create -n metaworld python=3.10 -y
conda activate metaworld
pip install mujoco
pip install metaworld
pip install websockets
pip install opencv-python
pip install packaging
pip install huggingface_hub
```

#### 2️⃣ Model Preparation

##### 📥 2.1 Download Model Weight

```bash
hf download MINT-SJTU/Evo1_MetaWorld --local-dir /path/to/save/checkpoint/
```

##### ✏️ 2.2 Configure the server and client

Pass the downloaded checkpoint directory with `--ckpt-dir` and select `--arm-key metaworld_robot --dataset-key metaworld_dataset`. Check these keys against the checkpoint's `norm_stats.json`, especially for older checkpoints. No server source edits are needed on this branch. Set the client's `SERVER_URL` to match `--host` / `--port`; use `127.0.0.1` for a client on the same machine.

#### 3️⃣ Run Meta-World Evaluation

```bash
# Terminal 1 — from the repository root, using the XPU environment above
conda activate Evo1_XPU
PYTHONPATH=Evo_1 python Evo_1/scripts/Evo1_server.py \
    --ckpt-dir /path/to/save/checkpoint/ --device xpu \
    --arm-key metaworld_robot --dataset-key metaworld_dataset \
    --host 127.0.0.1 --port 9000
```

```bash
# Terminal 2
conda activate metaworld

cd MetaWorld_evaluation

python mt50_evo1_client_prompt.py
```

---

### 🧪 LIBERO Benchmark

#### 1️⃣ Prepare the environment for LIBERO

```bash
conda create -n libero python=3.8.13 -y

conda activate libero

cd LIBERO_evaluation/

git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git

cd LIBERO

pip install -r requirements.txt

pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 torchaudio==0.11.0 --extra-index-url https://download.pytorch.org/whl/cu113

pip install -e .

pip install websockets

pip install huggingface_hub
```

#### 2️⃣ Model Preparation

##### 📥 2.1 Download Model Weight

```bash
hf download MINT-SJTU/Evo1_LIBERO --local-dir /path/to/save/checkpoint/
```

##### ✏️ 2.2 Configure the server and client

Pass the downloaded checkpoint directory with `--ckpt-dir`. Choose `--arm-key` and `--dataset-key` from its `norm_stats.json`: newer checkpoints commonly use `franka_ee_pose_delta` / `libero_10_no_noops_lerobot`, while older checkpoints may use `libero_robot` / `libero_4_datasets`. No server source edits are needed.

In [libero_client_4tasks.py](LIBERO_evaluation/libero_client_4tasks.py), set `ckpt_name` for the output logs and set `SERVER_URL` to `ws://127.0.0.1:9000` for a local server, or to your remote server's address. Match any port change with the server's `--port`.

#### 3️⃣ Run LIBERO Evaluation

```bash
# Terminal 1 — from the repository root; adjust keys to your checkpoint
conda activate Evo1_XPU
PYTHONPATH=Evo_1 python Evo_1/scripts/Evo1_server.py \
    --ckpt-dir /path/to/save/checkpoint/ --device xpu \
    --arm-key franka_ee_pose_delta --dataset-key libero_10_no_noops_lerobot \
    --host 127.0.0.1 --port 9000
```

```bash
# Terminal 2
conda activate libero

cd LIBERO_evaluation

python libero_client_4tasks.py
```
<br>

---

### 🧪 LIBERO-plus Benchmark

#### 1️⃣ Prepare the environment for LIBERO-plus

Prepare LIBERO-plus evaluation environment, detailed instructions can be found in [libero-plus-eval/README.md](libero-plus-eval/README.md). Follow Step 1 to Step 6 to set up the environment and download the necessary assets.

#### 2️⃣ Model Preparation

##### 📥 2.1 Download Model Weight

LIBERO-plus model use the same Evo-1 model weight as LIBERO, you can download it from HuggingFace:

```bash
hf download MINT-SJTU/Evo1_LIBERO --local-dir /path/to/save/checkpoint/
```

##### ✏️ 2.2 Configure the server

Use `--ckpt-dir`, `--arm-key`, and `--dataset-key` as described in step 2.2 of the [LIBERO Benchmark](#-libero-benchmark), matching the checkpoint's `norm_stats.json`. Use `--port` to change the server port and update the client configuration to match. No server source edits are needed.

#### 3️⃣ Run LIBERO-plus Evaluation

```bash
# Terminal 1 — from the repository root; adjust keys to your checkpoint
conda activate Evo1_XPU
PYTHONPATH=Evo_1 python Evo_1/scripts/Evo1_server.py \
    --ckpt-dir /path/to/save/checkpoint/ --device xpu \
    --arm-key franka_ee_pose_delta --dataset-key libero_10_no_noops_lerobot \
    --host 127.0.0.1 --port 9000
```

Open another terminal and run the evaluation script for LIBERO-plus, more specific instructions can be found in [libero-plus-eval/README.md](libero-plus-eval/README.md) Step 7. Following is an simple example of running the evaluation for the `libero_spatial` suite:
```bash
# Terminal 2
conda activate libero_plus
export LIBERO_CONFIG_PATH="$HOME/.libero-plus"
cd /path/to/libero-plus-eval

bash test_libero_plus.sh libero_spatial
```
<br>

---

### 🧪 RoboTwin Benchmark

RoboTwin (50 bimanual manipulation tasks in SAPIEN) uses a **policy-plugin** architecture: start the Evo-1 server, drop the Evo-1 policy adapter into a RoboTwin checkout, and launch RoboTwin's evaluator as the client.

#### 1️⃣ Prepare the environment for RoboTwin

RoboTwin is **not** bundled in this repo. Clone and install it separately (SAPIEN + CuRobo are required).

> **Version note**: all RoboTwin results in this repo were produced against the official
> [`stable_2.0`](https://github.com/RoboTwin-Platform/RoboTwin/tree/stable_2.0) branch.
> RoboTwin `main` has since migrated to the XPolicyLab evaluation stack and removed the
> `policy/` plugin layout these instructions rely on — make sure to clone `stable_2.0` as below.

```bash
conda create -n RoboTwin python=3.10 -y
conda activate RoboTwin

git clone -b stable_2.0 https://github.com/RoboTwin-Platform/RoboTwin.git
cd RoboTwin
pip install -r script/requirements.txt
pip install websockets

# CuRobo is REQUIRED — expert solvability check and scene setup use its motion planner
cd envs && git clone -b v0.7.8 --depth 1 https://github.com/NVlabs/curobo.git
cd curobo && python -m pip install -e . --no-build-isolation && cd ../..
```
> See the [RoboTwin README (`stable_2.0`)](https://github.com/RoboTwin-Platform/RoboTwin/tree/stable_2.0) for full setup (assets, SAPIEN, mplib).

#### 2️⃣ Model Preparation

##### 📥 2.1 Download Model Weight

```bash
hf download MINT-SJTU/Evo1_RoboTwin2_clean --local-dir /path/to/save/checkpoint/
```

##### ✏️ 2.2 Modify config

1. Pass the downloaded checkpoint directory with `--ckpt-dir`.
2. **`arm_key` / `dataset_key`: no server edit needed for RoboTwin.** The client sends them per request (`arm_key=aloha_joint`, per-task `dataset_key=robotwin_<task>`) and the server reads them from the payload. RoboTwin `norm_stats.json` is keyed **per task** (50 keys under `aloha_joint`), so a single fixed `dataset_key` would be wrong for 49/50 tasks — the per-request key is required.
3. (Optional) Change `--port` and the client server URL together.

##### 🔌 2.3 Install the Evo-1 policy plugin into RoboTwin

```bash
cp -r RoboTwin_evaluation/policy/Evo1  /path/to/RoboTwin/policy/Evo1
```

#### 3️⃣ Run RoboTwin Evaluation

```bash
# Terminal 1 — Evo-1 server, from the repository root
conda activate Evo1_XPU
PYTHONPATH=Evo_1 python Evo_1/scripts/Evo1_server.py \
    --ckpt-dir /path/to/save/checkpoint/ --device xpu \
    --host 127.0.0.1 --port 9000
```

```bash
# Terminal 2 — RoboTwin client, one task
conda activate RoboTwin
cd /path/to/RoboTwin/policy/Evo1

# Usage: bash eval.sh <task_name> [task_config] [ckpt_setting] [seed] [gpu_id] [server_url] [horizon]
bash eval.sh place_burger_fries demo_clean step_20000 0 0 ws://127.0.0.1:9000 37
```

Each task runs 100 episodes with expert solvability check; results are written under `RoboTwin/eval_result/`.

----

## 🧠 Training on Your Own Dataset

We support **lerobot v2.1** format, please convert your data to this format.

Below we will demonstrate how to prepare the dataset, modify configurations, and start the two-stage pretraining along with standard VLA finetuning.

### 🗂️ 1. Data Preparation
First, you need to download the dataset for pretraining. Taking the Libero dataset as an example, assuming you are located in the project root directory, run the following commands to download the dataset:

```bash
mkdir -p Evo1_training_dataset/libero_standard
cd Evo1_training_dataset/libero_standard

# 1) spatial
GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/datasets/IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot
cd libero_spatial_no_noops_1.0.0_lerobot
git lfs pull
cd ..

# 2) object
GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/datasets/IPEC-COMMUNITY/libero_object_no_noops_1.0.0_lerobot
cd libero_object_no_noops_1.0.0_lerobot
git lfs pull
cd ..

# 3) goal
GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/datasets/IPEC-COMMUNITY/libero_goal_no_noops_1.0.0_lerobot
cd libero_goal_no_noops_1.0.0_lerobot
git lfs pull
cd ..

# 4) libero_10
GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/datasets/IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot
cd libero_10_no_noops_1.0.0_lerobot
git lfs pull
cd ../../..
```
<br>

### ✏️ 2. Data Configuration & Norm Stats

#### ✏️ 2.1 Modify config.yaml
You need to modify the detailed config. For detailed dataset configuration (how to define suite, modify `config.yaml`, configure `cache_dir`, etc.), please refer to: [Detailed Tutorial for Dataset Configuration](Evo_1/dataset/data_preparation.md).

#### ✏️ 2.2 Compute Norm Stats
After configuring the `config.yaml`, it is necessary to calculate the statistical values (norm_stats) of each feature in the dataset:
```bash
cd Evo_1/
python -m dataset.compute_normstats dataset/config.yaml --action_horizon 50
```
Run the command above to compute the statistical characteristics for the datasets included in the config, which consist of max, min, q01, q99, mean, and std.

If an OOM error occurs while running the above code, you can run the streaming version instead:
```bash
cd Evo_1/
python -m dataset.compute_normstats_streaming dataset/config.yaml --action_horizon 50
```

<br>

### 🚀 3. Start Training

We use the two-stage training paradigm.

#### 🚀 3.1 Setup deepspeed

```bash
accelerate config     
```
You can check this [setup guide](deepspeed_setup_example.txt)

<br>

#### 🚀 3.2 Training Stage 1

We only train the integration module and action expert in stage 1.   

If you are training with multiple GPU, set `--num_processes` to the GPU number.  
You need to change the `--wandb_project`, `--run_name`, `--save_dir`, and `--cache_dir` base on your own config. You may also change other options based on your need.


```bash
conda activate Evo1

cd Evo_1/

accelerate launch --num_processes 1 --num_machines 1 --deepspeed_config_file ds_config.json scripts/train.py --wandb_project your_project_name --run_name Evo1_flash_libero4_stage1 --action_head flowmatching --use_augmentation --lr 1e-5 --dropout 0.2 --weight_decay 1e-3 --batch_size 16 --image_size 448 --max_steps 20000 --log_interval 10 --ckpt_interval 5000 --warmup_steps 1000 --grad_clip_norm 1.0 --num_layers 8 --horizon 50 --finetune_action_head --disable_wandb --prefetch_factor 2 --video_backend av --cache_dir /your/path/to/dataset_cache/evo1_libero_4_cache --vlm_name OpenGVLab/InternVL3-1B --dataset_config_path dataset/config.yaml --per_action_dim 24 --state_dim 24 --save_dir /your/path/checkpoints/stage1
```

<br>

#### 🚀 3.3 Training Stage 2
We perform Full-scale training in stage 2. You need to change the `--wandb_project`, `--run_name`, `--save_dir`, `--resume_path` and `--cache_dir` base on your own config. You may also change other options based on your need.

```bash
conda activate Evo1

cd Evo_1/

accelerate launch --num_processes 1 --num_machines 1 --deepspeed_config_file ds_config.json scripts/train.py --wandb_project your_project_name --run_name Evo1_libero_stage2 --action_head flowmatching --use_augmentation --lr 1e-5 --dropout 0.2 --weight_decay 1e-3 --batch_size 16 --image_size 448 --max_steps 80000 --log_interval 10 --ckpt_interval 5000 --warmup_steps 1000 --grad_clip_norm 1.0 --num_layers 8 --horizon 50 --finetune_vlm --finetune_action_head --disable_wandb --prefetch_factor 2 --video_backend av --cache_dir /your/path/to/dataset_cache/evo1_libero_4_seg_cache --vlm_name OpenGVLab/InternVL3-1B --dataset_config_path dataset/config.yaml --per_action_dim 24 --state_dim 24 --save_dir /your/path/checkpoints/stage2 --resume --resume_pretrain --resume_path /your/path/checkpoints/stage1/step_10000
```

<br>


#### 🚀 3.4 (Optional) Resume Training
If you want to resume the training process, you can use the following command (we use stage 2 as an example):

```bash
accelerate launch --num_processes 1 --num_machines 1 --deepspeed_config_file ds_config.json scripts/train.py --wandb_project your_project_name --run_name Evo1_libero_stage2_resume --action_head flowmatching --use_augmentation --lr 1e-5 --dropout 0.2 --weight_decay 1e-3 --batch_size 16 --image_size 448 --max_steps 80000 --log_interval 10 --ckpt_interval 5000 --warmup_steps 1000 --grad_clip_norm 1.0 --num_layers 8 --horizon 50 --finetune_vlm --finetune_action_head --disable_wandb --prefetch_factor 2 --video_backend av --cache_dir /your/path/to/dataset_cache/evo1_libero_4_seg_cache --vlm_name OpenGVLab/InternVL3-1B --dataset_config_path dataset/config.yaml --per_action_dim 24 --state_dim 24 --save_dir /your/path/checkpoints/stage2 --resume  --resume_path /the/checkpoint/path/you/want/to/resume/from/step_20000
```


## 🦾 4. Inference in Your Own Embodiment
We provide an example of inference client script [Evo1_client_xarm6](Evo_1/scripts/Evo1_client_xarm6.py) for xArm6.

The key is to construct an observation dict and pass it to the server.
```python
      obs = {
            # You need to change the image size to 448x448 before send in obs
            "image": [base_proc.tolist(), wrist_proc.tolist(), dummy_proc.tolist()],  
            # This shows which image is valid.
            "image_mask": [int(i) for i in [1, 1, 0]],
            # This is the state of the robot.
            "state": state.astype(float).tolist(),
            # This is the action mask that shows which action is valid.
            "action_mask": [[int(i) for i in action_mask[0]]],
            # This is the instruction of the task
            "prompt": task_instruction
      }

      try:
            # Send the observation to the server
            await ws.send(json.dumps(obs))
            result = await ws.recv()
            # Get the action chunk
            action_chunk = torch.tensor(json.loads(result))
            
      except Exception as e:
            print(f"❌ Inference Error: {e}")
            await asyncio.sleep(0.5)
            continue


```
## 🤖 5.Inference in Lerobot SO100/SO101

  For detailed instructions, please check out the `evo1-lerobot` branch.

<!-- We add our policy in /so100_evo1/lerobot-main/src/lerobot/policies/evo1/

### 🔧 5.1 Environment Setup for Collecting LeRobot v2.1 Data 

The environment for data collection is different from the environment used for evaluation, because collecting demonstrations requires compatibility with the LeRobot v2.1 dataset format.
```bash

# Create and activate the conda environment for data collection
conda create -y -n lerobot python=3.10
conda activate lerobot

# Clone the LeRobot repository
git clone https://github.com/huggingface/lerobot.git
cd lerobot

# Checkout the version compatible with v2.1 data format
git checkout v0.3.2

pip install -e .

pip install -e ".[feetech]"
```

## 🤖 5. Inference in Lerobot SO100/SO101

conda create -n Evo1_SO100 python=3.10

conda activate Evo1_SO100

#Install FlashAttention
wget https://ghproxy.net/https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp310-cp310-linux_x86_64.whl

pip install flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp310-cp310-linux_x86_64.whl

#Install LeRobot
conda install ffmpeg -c conda-forge

cd lerobot-main

pip install -e.

pip install -e ".[feetech]"

cd Evo_1/so100_evo1/

#Set your own LEROBOT_HOME which include the calibration file of so100
export HF_LEROBOT_HOME="Adress of your own LEROBOT_HOME"

pip install transformers accelerate

pip install timm
```
### ✏️ 5.3 Checkpoint modification

After you trained your model, you need to modify the checkpoint file to make it compatible with Lerobot SO100.

#### 5.3.1 Change the name of the config file
Rename the original file "config.json" to "model_config.json"

#### 5.3.2 Change camera name and image shape

Create a new config.json based on model_config.json.

We provide an example in [SO100_example_checkpoint](https://huggingface.co/MINT-SJTU/Evo1_SO100/tree/main)
```bash
hf download MINT-SJTU/Evo1_SO100 --local-dir /path/to/save/checkpoint/
```



The key is to change the camera name, image shape and rewrite the config.json to satisfy the Lerobot framework.

### 🚀 5.4 Run the Lerobot SO100/SO101

```bash
#Run the command
cd Evo-1/so100_evo1

lerobot-record \
    --robot.type=so100_follower \
    --robot.port=/dev/ttyACMXXXXXXX \
    --robot.id=your_so100_follower_arm_id \
    --robot.cameras="{ 
      front: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30},
      wrist: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}
    }" \
    --display_data=true \
    --dataset.repo_id=${HF_USER}/eval_evo1 \
    --dataset.single_task="prompt of your task" \
    --policy.path= /path/of/your/checkpoint/

#Command example
lerobot-record \
    --robot.type=so100_follower \
    --robot.port=/dev/ttyACM1 \
    --robot.id=new_follower_arm \
    --robot.cameras="{ 
      front_env: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30},
      side_env: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}
    }" \
    --display_data=true \
    --dataset.repo_id=yinxinyuchen/eval_evo1 \
    --dataset.single_task="Grab the green cube and put the cube in the green box" \
    --policy.path=/your/path/checkpoints/step_20000/
```
For reference, we also provide a recording that demonstrates how to evaluate Evo1 on SO100/SO101.
If you already have a trained checkpoint, please refer to the following links: \
[YouTube](https://www.youtube.com/watch?v=YzwkllipxXE) \
[bilibili](https://www.bilibili.com/video/BV1cg2QBhErT/) -->

## 📚 Citation
```bibtex
@article{lin2025evo,
  title={Evo-1: Lightweight Vision-Language-Action Model with Preserved Semantic Alignment},
  author={Lin, Tao and Zhong, Yilei and Du, Yuxin and Zhang, Jingjing and Liu, Jiting and Chen, Yinxinyu and Gu, Encheng and Liu, Ziyan and Cai, Hongyi and Zou, Yanwen and others},
  journal={arXiv preprint arXiv:2511.04555},
  year={2025}
}
```

## 📬 Contact

If you encounter any issues or have suggestions,  
please open an issue or start a discussion on GitHub.  
We sincerely welcome your feedback and contributions.

You can also scan the QR code below to connect with me or join chatting group on WeChat:

<p align="center">
<img src="readme_pics/taolin.jpg" width="200" height="300">
<img src="readme_pics/wechat_group.jpg" width="200" height="300">
</p>
