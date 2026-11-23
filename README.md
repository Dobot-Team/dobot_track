<div align="center">

# DobotTrack

### Target-Grounded Vision-Language-Action Learning for Embodied Person Tracking

Shengjun Deng<sup>1</sup>, Yinghan Zhang<sup>2,\*</sup>, Chengrui Wei<sup>3</sup>, Liu Liang<sup>3</sup>, Songyuan Liu<sup>3</sup><br>
Pengkun Zheng<sup>3,†</sup>, Yajun Zheng<sup>3</sup>, Ying Zhang<sup>3</sup>, Yuan Tian<sup>3</sup>, Xi Li<sup>3</sup>, Teng Wang<sup>4,\*</sup>

<sup>1</sup>Foshan University &nbsp; <sup>2</sup>Tsinghua University<br>
<sup>3</sup>Dobot Robotics &nbsp; <sup>4</sup>The University of Hong Kong<br>
<sup>*</sup>Corresponding authors &nbsp; <sup>†</sup>Project lead

<a href="https://dobot-team.github.io/dobottrack-web/"><img src="assets/paper/badge-github-page.svg" alt="GitHub Page" height="24"></a>&nbsp;
<img src="assets/paper/badge-dataset.svg" alt="Dataset (Coming soon)" height="24">&nbsp;
<a href="https://huggingface.co/dddsky/dobottrack"><img src="assets/paper/badge-weights.svg" alt="Weight (Download)" height="24"></a>&nbsp;
<a href="https://arxiv.org/abs/2611.09041"><img src="assets/paper/badge-paper.svg" alt="Paper on arXiv" height="24"></a>

</div>

## Overview

**DobotTrack** follows a person specified by a natural-language appearance description. It combines complementary **mask and box supervision** with **Q-identity**, a target-grounded visual history compressor, to predict future egocentric waypoints from a temporal window of RGB observations.

<img src="assets/paper/architecture.png?v=0c838b036d31" alt="DobotTrack architecture and Q-identity history compression" width="100%">

## News

- **[2026-11-23]** The [simulation data collection](#simulation-data-collection) and rollout filtering scripts are available.
- **[2026-11-11]** Model weights are available on [Hugging Face](https://huggingface.co/dddsky/dobottrack).
- **[2026-10-30]** Training and Habitat evaluation code are available.

## Real-world dataset

The manuscript describes **126 quadruped person-following episodes**, approximately **10.2 hours**, with **33 target appearance profiles** across indoor and outdoor conditions.

<img src="assets/paper/real_world_dataset.png" alt="Real-world dataset composition and representative annotated following sequences" width="100%">

| Data stage | Count |
|---|---:|
| Original RGB frames | 596,669 |
| Mask-annotated frames | 596,323 |
| Training samples after alignment and trajectory preprocessing | 565,994 |
| Front-facing RGB resolution | 960 × 540 |

Target localization with Qwen3.5 and segmentation with SAM3 are followed by manual review and correction. Clean masks provide target boxes and horizontal-position / apparent-scale labels.

## 1. Installation

Habitat simulation requires **Habitat-Sim 0.3.1 with Bullet**, matching the TrackVLA / EVT-Bench setup. Use **Python 3.10** for DobotTrack's model and SAM2 code. Dependency ranges are listed in [requirements.txt](requirements.txt).

### 1.1 NVIDIA OpenGL

Check the installed driver with `nvidia-smi`. On Ubuntu, match the NVIDIA OpenGL package to its driver branch; replace `570` below with your installed branch:

```bash
nvidia-smi
sudo apt-get install libnvidia-gl-570
sudo apt-get install --reinstall libglvnd-dev
sudo apt-get install ffmpeg
```

### 1.2 Build Habitat-Sim from source

Use a Python 3.10 virtual environment and compile the pinned `v0.3.1` release. The `--with-cuda` option requires an installed CUDA Toolkit with `nvcc`, in addition to the NVIDIA driver.

```bash
python3.10 -m venv ~/.venvs/dobottrack-sim
source ~/.venvs/dobottrack-sim/bin/activate
python -m pip install --upgrade pip
python -m pip install "setuptools<70" wheel "cmake>=3.18,<4" ninja "numpy<2"

sudo apt-get install -y build-essential git pkg-config ninja-build \
  libjpeg-dev libglm-dev libgl1-mesa-dev libegl1-mesa-dev \
  mesa-utils xorg-dev freeglut3-dev
nvcc --version

mkdir -p ~/src
cd ~/src
git clone --branch v0.3.1 --recursive \
  https://github.com/facebookresearch/habitat-sim.git habitat-sim-v0.3.1
cd habitat-sim-v0.3.1
python -m pip install -r requirements.txt "numpy<2"
python setup.py install --headless --with-cuda --bullet
python -c "import habitat_sim, magnum; print(habitat_sim.__version__)"
```

The flags enable headless rendering, CUDA features, and Bullet physics. See the upstream [source-build instructions](https://github.com/facebookresearch/habitat-sim/blob/v0.3.1/BUILD_FROM_SOURCE.md).

### 1.3 DobotTrack, Habitat-Lab, and PyTorch

Continue in the activated virtual environment:

```bash
cd ~/src
git clone https://github.com/Dobot-Team/dobot_track.git
cd dobot_track

python -m pip install --upgrade pip
python -m pip install -r requirements.txt "numpy<2" tensorboard
python -m pip install -e trackvla_bench/habitat-lab
```

Use a CUDA-capable PyTorch build compatible with the GPU and driver. The project requires `torch>=2.5.1`, `torchvision>=0.20.1`, and Transformers with native InternVL3 support. Keep the simulator-compatible NumPy constraint when installing additional dependencies.

### 1.4 SAM2 source

For mask supervision, prepare the local SAM2 source and a SAM2.1 Base+ checkpoint. The source directory is ignored by Git and is not included in a fresh clone.

```bash
git clone https://github.com/facebookresearch/sam2.git vla/sam2
git -C vla/sam2 checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4
```

Set `model.sam2_config.checkpoint` to the checkpoint file. Prepare the scenes, humanoids, robot assets, and benchmark episodes below before launching simulation.

## 2. Simulator assets and training data

Closed-loop evaluation requires benchmark episodes, scenes, humanoids, and robot assets. Place them inside `trackvla_bench/data/`, using the [original TrackVLA / EVT-Bench](https://github.com/ShaoanWang/TrackVLA) layout:

```text
dobot_track/
└── trackvla_bench/
    ├── evt_bench/                    # Evaluation code
    ├── habitat-lab/                  # Habitat code and benchmark YAMLs
    └── data/
        ├── datasets/track/
        │   ├── DT/{train/train.json.gz,val/val.json.gz}
        │   ├── STT/{train/train.json.gz,val/val.json.gz}
        │   └── AT/{train/train.json.gz,val/val.json.gz}
        ├── scene_datasets/
        │   ├── hm3d/{train,val,minival}/
        │   └── mp3d/<scene_id>/
        ├── humanoids/                # Avatar meshes and motion data
        └── robots/hab_spot_arm/
            ├── urdf/hab_spot_arm.urdf
            └── meshesColored/
```

Obtain the DT, STT and AT episode files and Spot robot assets from the original [TrackVLA repository](https://github.com/ShaoanWang/TrackVLA). Follow its dataset instructions for HM3D, MP3D and humanoid avatars; access to some assets requires accepting the providers' terms or requesting access. Scene identifiers in the episode files must resolve beneath `trackvla_bench/data/scene_datasets/`.

### Simulation data collection

The expert collector in `trackvla_bench/` runs against the training episodes and saves RGB and target-mask videos, per-step records (`*_info.json`), and per-episode summaries. Use the simulator environment and assets described above.

| Collection profile | Task | Simulator seed | Backoff distance (m) | Minimum following rate |
| --- | --- | ---: | ---: | ---: |
| `stt` | STT | 2 | 1.40 | 0.90 |
| `dt` | DT | 2 | 1.40 | 0.70 |
| `at` | AT | 2 | 1.40 | 0.80 |
| `dt-extra` | DT | 100 | 1.35 | 0.70 |

The DT batches use the same DT training episode definitions and are collected independently with the seed and backoff distance above. Backoff starts when the person is closer than the configured distance. The expert uses a 1.5 m path lookahead, samples NavMesh clearance to steer around obstacles, and turns to face the target while moving.

**1. Collect the four batches.** Run these commands from the repository root:

```bash
COLLECTION_ROOT="$PWD/outputs/collection"
for profile in stt dt at dt-extra; do
  GPU_ID=0 bash trackvla_bench/collect_training_rollouts.bash "$profile" "$COLLECTION_ROOT"
done
```

Each batch contains 7,257 input episodes, divided into 1,452 splits of up to 5 episodes. The launcher uses `run.py --run-type eval` with the training YAML, a 1.2 m follow distance, and a 2.0 m slowdown radius. For parallel collection, assign non-overlapping split ranges with `START_SPLIT` (inclusive), `END_SPLIT` (exclusive), and `GPU_ID`. Keep the same collection root across the splits of a profile.

**2. Select and pack the rollouts.** Use `--min-following-rate` to require both `success > 0` and the profile's following-rate threshold. Following rate is the number of following steps divided by the total steps. When the original rollout succeeded, the selector skips its `__dup` retries. It also skips rollouts without both videos or with unequal RGB and mask frame counts.

```bash
DATA_ROOT="$PWD/outputs/sim_dataset"
for profile in stt dt at dt-extra; do
  case "$profile" in
    stt) rate=0.90 ;;
    at) rate=0.80 ;;
    dt|dt-extra) rate=0.70 ;;
  esac
  python trackvla_bench/make_track_data.py \
    --input_root "$COLLECTION_ROOT/$profile" \
    --output_root "$DATA_ROOT/$profile" \
    --min-following-rate "$rate" --horizon 8 --dt 0.1 \
    --instruction-map "$PWD/trackvla_bench/instructions_en_to_zh.json"
done
```

Each packed root contains `frames/`, `masks/`, `jsonl/`, and `dataset.json`. The packer integrates the recorded actions with an inclusive horizon: `--horizon 8` writes nine trajectory points at 0.1 s intervals, starting 0.1 s after the current frame. Use both packed DT manifests as separate training inputs.

The collector emits English instructions. Use `dataset.json` for English training or `dataset_cn.json` for Chinese training. The command above uses the [English-to-Chinese lookup table](trackvla_bench/instructions_en_to_zh.json) from the original simulation data preparation. Each key is an exact English instruction. The Chinese manifest changes only the `instruction` field and uses the same frame and mask archives. Omit `--instruction-map` to generate just the English manifest. If a new rollout introduces an instruction missing from the table, the packer reports it so you can add the translation.

## 3. Model weights

Download the inference checkpoint and its configuration from [dddsky/dobottrack](https://huggingface.co/dddsky/dobottrack):

```bash
python -m pip install -U huggingface_hub
python - <<'PYCODE'
from huggingface_hub import hf_hub_download

for filename in ("model.ckpt", "config.yaml"):
    hf_hub_download(repo_id="dddsky/dobottrack", filename=filename,
                    local_dir="outputs/dobottrack/checkpoints")
PYCODE
```

Prepare an [InternVL3-1B-hf](https://huggingface.co/OpenGVLab/InternVL3-1B-hf) local model directory and a [SAM2.1 Base+ checkpoint](https://github.com/facebookresearch/sam2/blob/main/checkpoints/download_ckpts.sh). Set `model.model_path` and `model.sam2_config.checkpoint` in the downloaded `config.yaml` to their local paths. These external weights are not included in `model.ckpt`.

A trained policy should be distributed together with its resolved configuration:

```text
/path/to/experiment/checkpoints/
├── model.ckpt
└── config.yaml
```

Evaluation reconstructs the model from this configuration.

## 4. Evaluation

Run the following commands from the repository root in the prepared simulation environment.

Launch the complete evaluation set:

```bash
bash scripts/run_trackvla_habitat_eval.sh \
  --checkpoint outputs/dobottrack/checkpoints/model.ckpt \
  --config outputs/dobottrack/checkpoints/config.yaml \
  --trackvla-root trackvla_bench \
  --exp-config habitat-lab/habitat/config/benchmark/nav/track/track_infer_dt.yaml \
  --gpus 0,1,2,3,4,5,6,7 --chunks 1405 \
  --save-path outputs/evaluation/dt --seed 42
```

Select the corresponding `track_infer_stt.yaml` or `track_infer_at.yaml` for STT / AT. Saved outputs include episode JSON, shard summaries, and optional MP4 videos.

## 5. Training

Use the [Q-identity + Box + Mask configuration](configs/dobottrack_internvl3_1b_q_identity_box_mask.yaml). Set the local model, SAM2 weights, simulation data, and real-data paths in the YAML.

```bash
cp configs/dobottrack_internvl3_1b_q_identity_box_mask.yaml configs/local.yaml

# Train on 8 GPUs
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  scripts/train.py --config configs/local.yaml
```

## 6. Deployment

See [Jetson Orin deployment](deploy/dobottrack/README.md) for the default optimized workflow: native INT8 Vision, Box-selected Q-identity, fused W8A8 LLM and CUDA Graph streaming inference. The guide covers export, calibration, engine builds and causal replay.

## Results

Each cell is **SR ↑ / TR ↑ / CR ↓ (%)**. Multi-camera methods are reference results and are listed separately from single-view policies. `*` denotes co-training with general navigation data; `–` preserves an unavailable value or the source table's RL notation.

### Multi-camera references

| Method | Size | RL | STT | DT | AT |
|---|---:|:---:|---|---|---|
| ABot-N0* | 4B | – | 86.9 / 87.6 / 8.54 | 66.7 / 75.4 / 11.6 | 67.3 / 79.5 / 7.05 |
| NavFoM* | 7B | – | 88.4 / 80.7 / – | 62.0 / 67.9 / – | – |
| CoMaTrack* | 3B | ✓ | 92.1 / 90.3 / 0.9 | 74.2 / 80.5 / 2.1 | 57.5 / 73.4 / 12.0 |
| TrackVLA++ | 7B | – | 90.9 / 82.7 / 1.50 | 74.0 / 73.7 / 3.51 | 55.9 / 63.8 / 15.1 |

### Single-view comparison

| Method | Size | RL | STT | DT | AT |
|---|---:|:---:|---|---|---|
| Uni-NaVid* | 7B | – | 53.3 / 67.2 / 12.6 | 31.9 / 50.1 / 21.3 | 15.8 / 41.5 / 26.5 |
| NavFoM* | 7B | – | 85.0 / 80.5 / – | 61.4 / 68.2 / – | – |
| VLingNav* | 7B | ✓ | 88.4 / 81.2 / 2.1 | 67.7 / 73.5 / 5.5 | – |
| TrackVLA | 7B | – | 85.1 / 78.6 / 1.7 | 57.6 / 63.2 / 5.8 | 50.2 / 63.7 / 17.1 |
| TrackVLA++ | 7B | – | 86.0 / 81.0 / 2.10 | 66.5 / 68.8 / 4.71 | 51.2 / 63.4 / 15.9 |
| ReferTrack | 4B | – | 89.4 / 92.5 / 1.6 | 73.3 / 81.8 / 7.6 | 74.1 / 85.7 / 7.7 |
| **DobotTrack** | **0.8B** | – | **90.2 / 92.3 / 3.6** | **72.5 / 83.3 / 8.3** | **70.9 / 85.5 / 6.6** |


## Citation

```bibtex
@article{deng2026dobottrack,
  title={DobotTrack: Target-Grounded Vision-Language-Action Learning for Embodied Person Tracking},
  author={Shengjun Deng and Yinghan Zhang and Chengrui Wei and Liu Liang and Songyuan Liu and Pengkun Zheng and Yajun Zheng and Ying Zhang and Yuan Tian and Xi Li and Teng Wang},
  journal={arXiv preprint arXiv:2611.09041},
  year={2026},
  url={https://arxiv.org/abs/2611.09041}
}
```

## Acknowledgments

We thank the teams behind InternVL, SAM2, OmTrackVLA, TrackVLA / EVT-Bench, and Habitat.
