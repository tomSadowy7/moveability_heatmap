# Movability Heatmap

This repository contains the code for predicting **dense, per-pixel movability** from a single image. For every pixel,
the system estimates the horizontal force required to move the underlying object and whether a given robot arm can
reach it. Both networks operate purely per pixel, without segmentation or object masks at inference time, and are
trained entirely on simulated Mujoco scenes populated with scanned household objects and furniture with real-world masses.

- **Force network.** Maps an RGB image to a per-pixel distribution over push force, using a DINOv2 encoder, a DPT
  decoder and a mixture-of-experts output head.
- **Reachability network.** Maps an image, its depth map and a description of the robot's kinematics to a per-pixel
  probability that the arm can reach the object.

## Repository structure

| Module | Description |
|---|---|
| `asset_curation/` | Conversion of the ABO, YCB, ASOS, HILO and Google Scanned Objects datasets into Mujoco assets with visual meshes, convex collision geometry, mass and friction, together with object selection and mass lookup. The curated object lists used by all downstream stages are stored in `asset_curation/indexes/`. |
| `force_data/` | Generation of the force dataset. Furnished rooms are assembled from the curated objects and rendered from multiple viewpoints, and each object is labelled with the minimum horizontal force that moves it, obtained by simulated pushes and a binary search over force. |
| `force_net/` | The force network, including the model, output heads and loss, data caching, training, per-group evaluation and latency measurement. |
| `reach_data/` | Generation of the reachability dataset. Open-table and shelf scenes are populated with objects, and each object is labelled as reachable or not for each of 16 robot arms using inverse kinematics and motion planning. |
| `reach_net/` | The reachability network, conditioned on robot kinematics and trained on top of a frozen force-network encoder, with training and latency measurement. |
| `baselines/force/` | Force-estimation baselines, comprising vision-language models (Qwen3-VL, InternVL3, GLM-4.1V) and mass-estimation methods (image2mass, SIPhy, VoMP) converted to force, along with a common evaluation protocol. |
| `baselines/reach/` | Reachability baselines, comprising distance and inverse-kinematics heuristics, motion planning on the observed depth, and vision-language models, along with their evaluation. |

All scripts are run as modules from the repository root (e.g. `python -m force_net.train`). Usage and options are
documented in each script's docstring and via `--help`.

## Installation

```bash
python3 -m venv .venv
.venv/bin/pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
.venv/bin/pip install -r requirements.txt
export PYTHONPATH=$PWD MUJOCO_GL=egl
```

DINOv2 weights are downloaded through `torch.hub` on first use. The vision-language-model baselines require a separate
environment with `transformers >= 4.57`.

## Data

Raw datasets are expected in `data/` and converted assets in `assets/`. Neither directory is tracked by git.

| Dataset | Source | Location |
|---|---|---|
| ABO | Amazon Berkeley Objects (listings and 3D models) | `data/abo/` |
| YCB | YCB Object and Model Set (Google 16k meshes) | `data/ycb/google_16k/` |
| ASOS | Coles Object Set, Monash University | `data/asos/zips/` |
| HILO | HILO dataset, Zenodo | `data/hilo/HILO_Dataset/` |
| Google Scanned Objects | Google Research, via Gazebo Fuel | `data/gso_models/<name>/` |
| Robot models | MuJoCo Menagerie | `assets/mujoco_menagerie/` |

## Licences and acknowledgements

All object datasets are released under CC BY 4.0, and the converted assets retain this licence.

- **ABO.** Collins et al., "ABO: Dataset and Benchmarks for Real-World 3D Object Understanding", CVPR 2022. Credit: Amazon.com.
- **YCB.** Calli et al., "Benchmarking in Manipulation Research: Using the Yale-CMU-Berkeley Object and Model Set", IEEE Robotics & Automation Magazine, 2015.
- **ASOS.** Cosgun et al., "Australian Supermarket Object Set (ASOS): A Benchmark Dataset of Physical Objects and 3D Models for Robotics and Computer Vision", arXiv:2509.09720, 2025.
- **HILO.** Song, Banerjee and Kholgade Banerjee, "HILO: A Large-Scale Heterogeneous Object Dataset for Benchmarking Robotic Grasping Approaches", ICARA 2025.
- **Google Scanned Objects.** Downs et al., "Google Scanned Objects: A High-Quality Dataset of 3D Scanned Household Items", ICRA 2022.

This work builds on MuJoCo, MuJoCo Menagerie, DINOv2, CoACD and PyTorch.
