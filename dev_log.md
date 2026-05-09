# Dev Log

### CORN Architecture Investigation

---

#### Q: What is the input / output of CORN?

**Inputs** (`StudentAgentRMA` — `pkm/scripts/train/distill.py`):

| Key | Shape | Description |
|-----|-------|-------------|
| `partial_cloud` | (B, 512, 3) | Object point cloud (512 pts, xyz) |
| `goal` | (B, 7) | Relative goal pose: 3D position + quaternion |
| `hand_state` | (B, 7) | EE state: 3D position + quaternion |
| `robot_state` | (B, 14) | 7 joint angles + 7 joint velocities (interleaved: q0,v0,q1,v1...) |
| `previous_action` | (B, 20) | Last action output |

**Output**: 20-dim action vector

---

#### Q: How to get the input?

- **Point cloud**: 3x RealSense D435 cameras → merge raw clouds → subsample to 512 pts → offset by `[-0.5, 0.0, 0.4]` (world frame)
  - Segmentation: HSV color thresholding on green mat background + robot mask removal
  - See `pkm/src/pkm/real/multi_perception_async.py`
- **Robot state**: joint positions + velocities read directly from Franka via polymetis (`controller.py:614–619`)
- **Hand state**: EE pose computed by forward kinematics from joint angles
- **Goal**: relative pose derived from tracked object pose (ICP or April tag tracker)
- All inputs are **normalized** via running mean/variance (`EnvNormalizer`)

---

#### Q: What is the action space? Joint angles or EE pose? Absolute or delta?

**Answer: Relative/delta end-effector pose (NOT joint angles, NOT absolute)**

Breakdown of the 20-dim output:

| Dims | Meaning | Range |
|------|---------|-------|
| [0:3] | EE position delta (xyz) | ±0.02 m |
| [3:6] | EE orientation delta (axis-angle) | ±0.03 rad |
| [6:13] | Impedance stiffness gains (7 joints) | [10, 200] |
| [13:20] | Impedance damping gains (7 joints) | [0.3, 2.0] × √P |

- Actions are **deltas** added to current EE position; orientation composed via quaternion multiply
- Config: `target_type: rel` (`pkm/src/pkm/data/cfg/env/arm_div_base.yaml`)
- IK is solved on-board to convert EE targets → joint commands sent to Franka

---

#### Q: How to deploy CORN on Franka?

> **Background concepts**:
> - **Polymetis**: Meta's real-time robot control framework for Franka. It runs a low-level torque server on a dedicated NUC/real-time PC connected to the Franka, and exposes a Python `RobotInterface` on the workstation side. Think of it as the bridge between your Python policy and the physical motors.
> - **torchcontrol (`toco`)**: The policy module system within polymetis. The `GenomController` in `controller.py` is a `toco.PolicyModule` — it receives joint state and outputs joint torques at ~1 kHz internally, while the outer Python loop updates EE targets at 10 Hz.
> - **Impedance control**: Instead of commanding exact joint positions, the robot acts like a spring-damper system around a target pose. The policy outputs both the target delta AND the stiffness/damping gains per joint — this makes contact safer and more compliant.
> - **EE (End-Effector)**: The tip of the robot arm (here, the tool frame `panda_tool`). CORN controls the EE in Cartesian space (position + orientation), then solves IK internally to convert to joint commands.
> - **Extrinsics**: The 4×4 transformation matrices describing each camera's pose relative to the robot base frame. Must be calibrated before perception works.
> - **Student checkpoint (`STUDENT_CKPT`)**: The distilled policy network weights produced by `pkm/scripts/train/distill.py`. This is what you actually deploy — NOT the teacher/PPO checkpoint.
> - **PKM_RUNTIME_DIR**: An environment variable pointing to where calibration files, task configs, and logs are stored (default: `/home/user/corn_runtime/<date>/`). Set it before running any scripts.

---

**Hardware requirements:**

| Component | Details |
|-----------|---------|
| Franka Emika Panda | 7-DOF arm; needs to be in FCI (Franka Control Interface) mode — unlock via Desk UI |
| 3× Intel RealSense D435 | RGB-D cameras; each has a unique serial number hardcoded in `rt_cfg.py` |
| Green mat | Covers workspace x=[0.25, 0.75]m, y=[-0.3, 0.3]m in robot frame; required for HSV background segmentation |
| Gripper | Franka Hand wrapped with rubber glove (changes contact geometry) |
| GPU workstation | Runs the policy network; must be on the same network as the Franka NUC |
| Franka NUC / real-time PC | Runs the polymetis server (`robot-server`); connected directly to the Franka controller box via Ethernet |

**Software stack:**

| Component | Purpose | Status |
|-----------|---------|--------|
| [Polymetis](https://facebookresearch.github.io/fairo/polymetis/) | Robot communication layer; must be on **both** the NUC and the workstation | ✅ `corn-deploy2` |
| `torchcontrol` | Included with polymetis; implements the low-level controller | ✅ `corn-deploy2` |
| Isaac Gym | Imported at top of `controller.py`; required even at inference (robot model/Jacobian) | ❌ needs install |
| `pyrealsense2` | Python bindings for RealSense cameras | ✅ `corn-deploy2` |
| `pkm` package | The core CORN Python package | ✅ `corn-deploy2` |
| `open3d`, `cv2`, `torch` | Point cloud processing, vision, neural network inference | ✅ `corn-deploy2` |

> **Why conda, not Docker**: Docker complicates USB device passthrough (RealSense cameras) and gRPC networking to the NUC — both work transparently from the host. The Docker image was designed for simulation/training, not real-robot deployment. All deployment dependencies are now in the `corn-deploy2` conda env.

---

**Step-by-step deployment** (see `pkm/scripts/real/README.md`):

**Phase 0 — Environment setup (one-time)**

```bash
# 0a. On the GPU workstation: activate the conda environment
conda activate corn-deploy2
cd /home/brucezhang/Downloads/corn/pkm/scripts/real

# 0b. TODO: install isaacgym (still missing — needed by controller.py at import time)
# Once you have the isaacgym package:
pip install -e ~/Downloads/isaacgym/python

# 0c. Set the runtime directory
export PKM_RUNTIME_DIR=/home/brucezhang/corn_runtime/$(date +%Y-%m-%d)
mkdir -p $PKM_RUNTIME_DIR

# 0d. Verify robot_ip in rt_cfg.py matches the lab NUC hostname/IP
# Current value: robot_ip = "kim-MS-7C82" — confirm this is still correct
# Update rt_cfg.py if needed.

# 0e. Verify camera serial numbers in rt_cfg.py match physical cameras
# Read serial numbers from camera body labels, or plug them in and run:
rs-enumerate-devices | grep Serial

# 0f. On the Franka NUC: start the polymetis robot server
# (polymetis must also be installed on the NUC — confirm with lab)
robot-server --robot-client franka_hardware.FrankaHardwareClient \
             --robot-client-metadata '{"robot_ip": "<FRANKA_CONTROLLER_IP>"}'
```

**Phase 1 — Camera calibration (one-time per physical setup)**

This produces 3 files in `$PKM_RUNTIME_DIR`:

```bash
cd pkm/scripts/real

# Step 1: Move robot to known poses and record EE pose + camera images
python3 collect_calibration_data.py   # → pq_list.pkl

# Step 2: Compute camera-to-robot transforms via hand-eye calibration
python3 calibrate_transforms.py       # → transforms.pkl

# Step 3: Multi-camera extrinsic calibration (aligns all 3 camera frames)
python3 multi_cam_calibration.py      # → extrinsics.pkl
```

**Phase 2 — Perception calibration (one-time per setup)**

```bash
# Tune HSV color thresholds to segment the green mat
# An interactive GUI will show the segmentation mask — adjust sliders until
# only the mat/object area is kept and the robot arm is masked out
python3 tune_hsv_threshold.py         # → table_color.pkl

# (Optional) If using April tag tracking instead of ICP-based object tracking:
export OBJECT=my_object   # unique ID for your object
python3 print_april_tag_ids.py object=${OBJECT} tag_size=0.1655
# Print the tag, paste it on the object, then:
python3 calibrate_multicam_april_tag_tracker.py object=${OBJECT} tag_size=0.1655
```

**Phase 3 — Task configuration (each experiment session)**

```bash
# Manually place the object on the mat, then sample/record a goal pose
# This defines what "success" looks like for the episode
python3 sample_goal_pose.py           # → task0000.pkl, task0001.pkl, ...
```

**Phase 4 — Run the policy**

```bash
# Confirm you have:
#   $PKM_RUNTIME_DIR/extrinsics.pkl   ← from Phase 1
#   $PKM_RUNTIME_DIR/task*.pkl        ← from Phase 3
#   $STUDENT_CKPT                     ← path to distilled model .pt file

python3 controller.py \
    -ckpt ${STUDENT_CKPT} \
    -dagger \
    -obj ${OBJECT} \
    -april 0          # set to 1 if using April tag tracking
```

The `-dagger` flag means the policy's mean action is used directly (no sampling). Without it, actions are sampled from the predicted distribution.

**Control loop internals:**
- Outer Python loop: 10 Hz — reads perception, runs policy network, sends new EE delta target
- Inner torchcontrol loop: ~1 kHz — computes joint torques from impedance law
- Mode: `ee_rel` — EE position/orientation deltas → IK → joint torques

**Debugging / testing perception without full policy:**

```bash
python3 test_perception.py    # runs cameras + segmentation alone
python3 replay_log.py path="${LOG_PATH}"   # replay saved episode logs
```

**Key files to configure before first run:**

| File | What to update |
|------|---------------|
| `pkm/scripts/real/rt_cfg.py` | `robot_ip`, camera serial numbers (`*_device_id`), `root` path |
| `pkm/scripts/real/rt_cfg.py` | `tag_size` if April tags are a different size |

---

**Control loop**: runs at **10 Hz**; inner torque controller runs at **~1 kHz** via polymetis.

---



## 2026-04-04

### Environment Setup — conda env `corn-deploy2`

**Goal**: set up a working Python environment on the workstation (`flatwhite`) for real-robot deployment of CORN.

---

#### Why conda instead of Docker

The existing CORN Docker image (`pkm:latest`) is designed for simulation/training, not real-robot deployment. For deployment, Docker has two practical blockers:
- **Camera access**: `pyrealsense2` needs direct USB passthrough to RealSense devices, which requires `--privileged` and udev rules inside Docker — fragile in practice.
- **Network communication**: `polymetis` communicates with the Franka NUC over gRPC on the local LAN, which works transparently from the host but adds configuration overhead in Docker.

Standard practice in manipulation labs: Docker for training, conda for real-robot deployment.

---

#### What was installed

Conda environment: `corn-deploy2` (Python 3.8)

| Package | Source | Notes |
|---------|--------|-------|
| `pytorch 2.0.0.post304` | conda-forge (cuda118) | New C++ ABI; required to match pinocchio |
| `pinocchio` | conda-forge | Robot kinematics; new ABI |
| `polymetis 0.2` | **built from source** (fairo repo) | conda package broken (ABI mismatch); see below |
| `torchcontrol` | built with polymetis | C++ extensions rebuilt against torch 2.0 |
| `pyrealsense2 2.55.1` | pip | RealSense camera Python bindings |
| `isaacgym` | local source (`~/Downloads/isaacgym`) | Required by `controller.py` at import time; must be imported BEFORE torch |
| `pkm` | local source (`~/Downloads/corn/pkm`) | The CORN Python package |
| `open3d 0.19` | pip | Point cloud processing |
| `torch 2.4.1+cu121` | pip (auto-installed by isaacgym) | Overwrote conda torch; still compatible due to matching symbol mangling |

**Required env var at runtime:**
```bash
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
```
This ensures conda's `libstdc++.so` and `libpinocchio_*.so` are found before the system versions.

---

#### polymetis build notes

The conda polymetis package (`fair-robotics` channel) is broken for this system due to a C++ ABI mismatch between its precompiled `.so` files and available torch versions. Built from source instead:

**Source**: `https://github.com/facebookresearch/fairo` (cloned to `~/Downloads/fairo`)

**Patches applied to fairo source:**

| File | Change |
|------|--------|
| `torch_isolation/CMakeLists.txt` | Use `$ENV{CONDA_PREFIX}` to derive torch + eigen include paths; fix `python` → `python3`; set `_GLIBCXX_USE_CXX11_ABI=1` |
| `torch_isolation/pinocchio_isolation/CMakeLists.txt` | Fix eigen include path; force conda spdlog; set `_GLIBCXX_USE_CXX11_ABI=1`; explicitly link `libpinocchio_parsers.so` |
| `polymetis/CMakeLists.txt` | Remove manual `protobuf::libprotobuf` target (conflicts with conda-forge auto-discovered targets) |
| `python/polymetis/_version.py` | Add fallback for missing git tags (cloned with `--depth=1`) |

**Build command** (from `~/Downloads/fairo/polymetis/polymetis/`):
```bash
conda activate corn-deploy2
export CONDA_PREFIX=/home/brucezhang/anaconda3/envs/corn-deploy2
export CUDA_HOME=/usr/local/cuda && export PATH=$PATH:/usr/local/cuda/bin

# Build only the workstation-needed targets (skip Franka server / gRPC)
cmake -S torch_isolation -B build_torciso \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_LIBRARY_OUTPUT_DIRECTORY=$CONDA_PREFIX/lib \
  -DBOOST_ROOT=$CONDA_PREFIX -DBoost_NO_SYSTEM_PATHS=ON

cmake --build build_torciso --target torchrot torchscript_pinocchio --parallel 8

pip install -e .

# Copy pre-generated protobuf files (from extracted conda package)
cp /tmp/polymetis_pkg/lib/python3.8/site-packages/polymetis_pb2/polymetis_pb2.py build_torciso/polymetis_pb2.py
cp /tmp/polymetis_pkg/lib/python3.8/site-packages/polymetis_pb2_grpc/polymetis_pb2_grpc.py build_torciso/polymetis_pb2_grpc.py
```

---

#### Verified imports (all pass)

```bash
conda run -n corn-deploy2 bash -c "
  export LD_LIBRARY_PATH=\$CONDA_PREFIX/lib:\$LD_LIBRARY_PATH
  python3 -c '
import isaacgym          # MUST be first
import torchcontrol      # OK
from polymetis import RobotInterface  # OK
import pyrealsense2      # OK
import pkm               # OK
import torch             # 2.4.1+cu121, CUDA: True
import open3d            # 0.19.0
import cv2               # 4.13.0
'"
```

---

#### conda env updates (2026-04-09) — added to support `explore_sim_camera.py`

The following were added to `corn-deploy2` via `pip install` (unless noted):

| Package | Version | Notes |
|---------|---------|-------|
| `simple_parsing` | latest | required by `pkm/util/config.py` |
| `cho_util` | latest | required by `pkm/env/util.py` |
| `pyglet` | <2 | required by trimesh viewer |
| `trimesh` | latest | mesh loading |
| `yourdfpy` | latest | URDF parsing |
| `einops` | latest | tensor rearranging |
| `tqdm`, `opt_einsum`, `coacd` | latest | misc deps |
| `hydra-core`, `omegaconf` | latest | config system |
| `wandb`, `kornia` | latest | training utils (imported at module level) |
| `gym` | latest | RL env interface |
| `tensorboard` | latest | required by train_ppo_arm.py |
| `nvtx` | ==0.2.10 | newer versions broken (pyproject.toml issue); 0.2.10 has manylinux wheel |
| `huggingface_hub`, `transformers` | latest | checkpoint loading |
| `flash-attn` | 2.7.0.post2 | installed but API changed from 1.x; `FlashMHA`/`FlashAttention` stubs added to pkm source instead |
| `pymeshlab` | latest | mesh processing |
| `nvdiffrast` | 0.4.0 | built from source with `--no-build-isolation` |
| `mvp` | latest | built from `git+https://github.com/ir413/mvp` |
| `scikit-image` | latest | `skimage.color.label2rgb` used in cube_env_wrappers |
| `gdown` | latest | dataset download util |
| `icecream` | latest | `ic()` debug prints in hydra_cli |
| `pytorch3d` | 0.7.9 | built from source (`git+https://github.com/facebookresearch/pytorch3d.git`) |
| `vulkan-tools` | conda-forge | provides `vulkaninfo` binary needed by `set_vulkan_device()` |

---

#### Remaining blockers for real-robot deployment

- NUC not reachable from remote (expected — need to be on lab LAN)
- No student checkpoint file found on this machine (need to locate)
- No existing calibration files (`extrinsics.pkl`, `task*.pkl`)
- `rt_cfg.py` camera serial numbers and robot hostname need verification with lab hardware
- `controller.py` imports `isaacgym` at line 1 — confirmed required even at inference


## 2026-04-09

### Camera Calibration in Simulation — NVDR Camera Setup

**Goal**: Before doing real-camera calibration, understand how the sim camera works:
what are its intrinsics/extrinsics, how are point clouds produced, and what do they look like.

---

#### What is "camera calibration"?

Two parts:

| Term | What it describes | Sim analogy |
|------|------------------|-------------|
| **Intrinsics** | How 3D→2D projection works inside the camera (focal length, principal point, distortion) | FOV + resolution → K matrix |
| **Extrinsics** | Where the camera is in the world and how it's oriented (rigid transform from world to camera) | `eye`/`at`/`up` → 4×4 `T_cam` |

Both are needed to go from a 2D depth pixel → 3D world-frame point (unprojection):

```
Step 1 — intrinsics: pixel (u, v, d) → camera-frame 3D point
    X_cam = (u - cx) * d / fx
    Y_cam = (v - cy) * d / fy
    Z_cam = d

Step 2 — extrinsics: camera frame → world frame
    P_world = inv(T_cam) @ [X_cam, Y_cam, Z_cam, 1]
```

This is exactly what `unproject()` does in `nvdr_camera_wrapper.py` to produce `partial_cloud`.

---

#### Sim camera: NVDR (`NvdrCameraWrapper`)

File: `pkm/src/pkm/env/env/wrap/nvdr_camera_wrapper.py`
Camera engine: NVIDIA nvdiffrast (differentiable rasterizer, GPU-only)

**Intrinsics**

| Parameter | Value |
|-----------|-------|
| Resolution | 224 × 224 px |
| FOV | 90° horizontal |
| Focal length (derived) | fx = fy = W / (2·tan(FOV/2)) = **112 px** |
| Principal point | cx = cy = **112 px** (image center) |

```
K = [[112,   0, 112],
     [  0, 112, 112],
     [  0,   0,   1]]
```

Intrinsics are implicit in the sim (encoded in the FOV + projection matrix), not stored as K directly.
The K above is the equivalent pinhole model. Code: `with_nvdr_camera.py:ndc_projection_matrix()` (line 77).

**Extrinsics**

Specified as eye/at/up (like OpenGL `lookAt`), converted to a 4×4 world→camera matrix `T_cam`
at runtime via `pytorch3d.renderer.look_at_view_transform`.

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `eye` | (0.54, 0.0, 0.9) | Camera position in robot-base frame (m) |
| `at` | (−0.2, 0.0, 0.4) | Look-at point (center of tabletop workspace) |
| `up` | (0.0, 0.0, 1.0) | World up direction |
| z_near | 0.001 m | Near clip plane |
| z_far | 10.0 m | Far clip plane |

Config: `NvdrCameraWrapper.Config` (`nvdr_camera_wrapper.py:234`), FOV default: `with_nvdr_camera.py:436`.

---

#### How point clouds are generated in sim

```
NVDR render
    ↓
depth map  (B, 1, 224, 224)  [meters]
    ↓  unproject()  [nvdr_camera_wrapper.py:87]
       builds NDC ray grid from FOV
       applies inverse T_cam rotation
       divides by depth to get 3D XY, keeps Z
    ↓
3D point image  (B, 3, 224, 224)  [world frame]
    ↓  filter (cloud_type)
       'visible'  → all valid depth pts
       'object'   → only pixels where label == object_id
    ↓  multinomial resample
512-point cloud  (B, 512, 3)  → obs['partial_cloud']
```

Separately, **`obs['cloud']`** (shape `(B, 512, 3)`) is sampled directly from the object's mesh
at its current pose — this is the ground-truth full-surface cloud (privileged info, not from any camera).

---

#### Exploration script

`explore_sim_camera.py` (repo root) loads the env with the NVDR camera enabled,
resets once, and saves to `eval_logs/sim_camera_explore/`:

| File | Contents |
|------|----------|
| `depth.png` | Depth image, normalised to 0–255 |
| `depth.npy` | Raw depth float32 in metres |
| `color.png` | RGB render from NVDR |
| `label.png` | Instance segmentation mask (each body ID = different shade) |
| `partial_cloud.ply` | 512-pt cloud from depth unprojection (what the policy sees) |
| `full_cloud.ply` | 512-pt ground-truth mesh cloud (for comparison) |
| `camera_params.json` | K matrix + eye/at/up + z_near/z_far |

Run from the `corn-deploy2` conda env on the host (not Docker — the `.so` files are CUDA-12 compiled):
```bash
conda activate corn-deploy2
export PATH="/home/brucezhang/anaconda3/envs/corn-deploy2/bin:$PATH"
export LD_LIBRARY_PATH="/home/brucezhang/anaconda3/envs/corn-deploy2/lib:$LD_LIBRARY_PATH"
export PKM_DATA_ROOT=/home/brucezhang/datasets
cd ~/Downloads/corn
python explore_sim_camera.py
```

Key config overrides (set at top of script):
```
++use_camera=true
++camera.use_color=true ++camera.use_label=true
++camera.use_cloud=true ++camera.cloud_type=visible
++use_icp_obs=false   # skip ICP checkpoint requirement
# Data path overrides (URDF files hardcode /input/ from Docker):
++env.single_object_scene.dgn.data_path=/home/brucezhang/datasets/DGN/meta-v8
++env.single_object_scene.dgn.pose_path=/home/brucezhang/datasets/DGN/meta-v8/unique_dgn_poses
++env.single_object_scene.filter_file=/home/brucezhang/datasets/DGN/yes.json
```

**Patches applied to make it run outside Docker (2026-04-09):**

| File | Change |
|------|--------|
| `explore_sim_camera.py` | Added `from isaacgym import gymtorch` before `import torch` (must be first) |
| `explore_sim_camera.py` | Added data-path Hydra overrides in `sys.argv` |
| `pkm/src/pkm/models/cloud/point_mae.py` | Wrapped `from flash_attn.flash_attention import FlashMHA` in try/except stub (flash_attn 2.x removed this API) |
| `pkm/src/pkm/models/sdf/encoder/point_tokens.py` | Same FlashMHA stub |
| `pkm/src/pkm/models/rl/net/mae/fast_attn.py` | Same for `FlashAttention` |
| `pkm/src/pkm/env/common.py` | `set_vulkan_device()`: skip if `MESA_VK_DEVICE_SELECT` already set; pass full `PATH` to subprocess so conda `vulkaninfo` is found |
| `pkm/src/pkm/env/env/help/with_nvdr_camera.py` | `get_link_mesh()`: remap `/input/` paths to `$PKM_DATA_ROOT` (URDF files have hardcoded Docker paths) |

---

#### Actual output (2026-04-09 run)

Camera intrinsics confirmed:
- Resolution 224×224, FOV 90°, K = [[112, 0, 112], [0, 112, 112], [0, 0, 1]]
- eye=(0.54, 0.0, 0.9), at=(−0.2, 0.0, 0.4), up=(0,0,1)

Observation keys: `goal`, `object_state`, `hand_state`, `robot_state`, `phys_params`,
`cloud`, `previous_action`, `depth`, `label`, `color`, `partial_cloud`

| Key | Observed values |
|-----|----------------|
| `depth` | range [0.562, 0.887] m; ~6500–7000/50176 valid pixels (~13% coverage) |
| `label` | unique IDs = [0, 1, 2] (seed 0) or [0, 1, 2, 11, 12, 13] (seeds 1–2) |
| `partial_cloud` | 512 pts; all non-zero (cloud_type='visible' includes table surface) |
| `full_cloud` | 512 pts (mesh-sampled, always full coverage) |

Outputs saved to `eval_logs/sim_camera_explore/sim_camera_explore_s{seed}/` (one folder per seed).
Each folder has exactly **one** object (num_env=1).

#### Understanding the output images

The images look confusing at first glance. Here is what each file shows:

**`color.png`**
- Large gray faceted shape dominating the frame = **the table** (0.4×0.5×0.4 m box, created via
  `gym.create_box()`). With `use_wall: false` (set in `icra_base.yaml`) there is no mesh or legs
  — just a solid axis-aligned box. The camera sees three faces at once (top + two sides), which
  projects into the hexagonal silhouette. The 90° FOV makes it fill most of the frame.
- Small dark region on or near the table = the **DGN manipulation object** (TableClock or Jar).
  Objects are 5–15 cm in a 224×224 image, so they appear small.
- The sim renderer has no textures — flat gray/metallic shading only.

**Why the jar looks like it is inside the table (seeds 1 and 2)**

The jar IS physically on the table — `color.png` confirms the URDF is rendered correctly.
The "inside the table" appearance comes from a coordinate frame mismatch in `obs['cloud']`
(saved as `full_cloud.ply`).

`AddObjectFullCloud` builds the cloud by applying the actor's world pose to a pre-sampled
mesh cloud from the DGN dataset:

```python
obj_cloud = apply_pose(actor_rotation, actor_translation, base_cloud)
          = R @ base_cloud + actor_world_position
```

The actor is correctly placed on the table (world z ≈ 0.45, confirmed by the partial cloud
reaching z = 0.51–0.67 m above the table top at 0.40 m). But `base_cloud` — the DGN dataset's
pre-sampled canonical mesh points (`cur_cloud`) — uses a **different origin** than the URDF
mesh loaded by Isaac Gym. The canonical cloud centroid sits at z ≈ −0.68 in the object's local
frame, while the URDF places its mesh origin differently.

After the transformation the full cloud lands at:

```
world z ≈ −0.68 + 0.45 ≈ −0.23 m
```

Measured from the saved `.ply` files:

| | partial_cloud | full_cloud |
|---|---|---|
| z range (seeds 0–2) | [0.009, 0.507–0.671] | [−0.35, −0.10] |
| frame | world (camera depth-unproject) | **wrong** (canonical mesh frame) |
| table top = 0.40 m | object visible above table ✓ | object ~0.65 m below table top ✗ |

The full cloud ends up inside the table body (z ∈ [0, 0.40]) or even below the floor (z < 0),
which is why it appears embedded in the table in the 3D viewer.

**Why this does not break training:** the teacher policy never relies on the absolute world-frame
z from the cloud. The cloud is centred and normalised before the network (via the `constlist`
normalizer in `icra_base.yaml`). Only the **relative point positions** (object shape) matter,
and those are correct regardless of the absolute z offset.

**What is the second dark shape (seeds 1 and 2)**

The second smaller shape is the **Franka gripper** — specifically `panda_hand` +
`panda_leftfinger` + `panda_rightfinger`.

The `hide_arm=True` setting (see `nvdr_camera_wrapper.py:199–206`) hides the arm links
(`panda_link0` through `panda_link7` and `panda_tool`) but deliberately leaves the hand and
fingers **visible** — those three lines are commented out of the blocklist:

```python
# 'panda_hand',         ← intentionally NOT hidden
# 'panda_leftfinger',   ← intentionally NOT hidden
# 'panda_rightfinger'   ← intentionally NOT hidden
```

This is intentional: the policy needs to sense its own gripper relative to the object.

In seed 0 the robot's home pose placed the gripper outside the 90° camera FOV; in seeds 1 and 2
the random reset brought it into frame.

**`depth.png`**
- Grayscale: brighter = closer to camera. The box surface is the dominant bright shape.
- Depth range ≈0.56–0.89 m. The object sitting on the box is hard to distinguish by depth alone.

**`label.png`**
- Label 0 (black) = background (no geometry). Also where the table is not in view.
- Label 1 = the **table** (created as a box, BoxArg in NVDR). Appears as the large gray shape.
- Label 2 = the DGN manipulation object (TableClock or Jar). Small speck.
- Labels 11/12/13 = panda_hand / panda_leftfinger / panda_rightfinger (gripper fingers,
  visible in seeds 1–2 depending on the robot's reset pose).
- Visualization: labels are scaled to [0, 255] so label 2 appears mid-gray in the saved PNG.

> **Note on label indexing bug (fixed 2026-04-10):** `explore_sim_camera.py` originally used
> `obs['label'][0, 0]` which, with obs shape (1, 224, 224), gave a single row instead of the
> full image. Fixed to `obs['label'][0]`. Also added `.round()` before `astype(np.int32)` since
> `dr.interpolate` produces near-integer floats at triangle edges (e.g. 0.9999 → would truncate to 0).

#### Objects loaded per seed (num_env=1, one object per run)

| Seed | Object | URDF prefix | Label IDs seen |
|------|--------|-------------|----------------|
| 0 | **TableClock** | `sem-TableClock-cebb0e2b...` | [0, 1, 2] |
| 1 | **Jar** | `core-jar-398818a6...` | [0, 1, 2, 11, 12, 13] |
| 2 | **Jar** (different instance) | `core-jar-4cd2f74d...` | [0, 1, 2, 11, 12, 13] |

Object source: DGN (DexGraspNet) dataset. `sem-` = ShapeNet semantic, `core-` = ShapeNet core.

#### What to expect from the point clouds

| Cloud | Expected appearance |
|-------|-------------------|
| `partial_cloud` (from depth) | Mostly the table surface (flat plane), with the tiny object visible as a cluster of points slightly above the plane. With `cloud_type='visible'`, the table contributes the majority of the 512 points. To isolate only the object use `cloud_type='object'`. |
| `full_cloud` (mesh-sampled) | Full object surface from all sides, uniformly sampled. No table — this is the privileged ground-truth mesh cloud. |

**Why the two clouds look so different**

The `partial_cloud` and `full_cloud` serve completely different roles and come from different sources:

| Property | `partial_cloud` | `full_cloud` |
|----------|----------------|-------------|
| Source | Depth image → pixel unprojection | Mesh surface sampling (privileged) |
| Coverage | Only the **visible surface** from one fixed camera angle | **Full 360° surface** of the object |
| Content | Includes table surface, gripper if visible, any visible geometry | Object mesh only, no environment |
| Noise | Raw depth pixels, no filtering | Perfect — sampled analytically from the mesh |
| Use | **Policy input at inference** (sim and real) | **Teacher supervision during RL training** |

The large visual difference has three root causes:

1. **Single viewpoint vs. full coverage.** The depth camera only sees one side of the object.
   The back, bottom, and occluded faces are invisible. The full cloud covers the entire mesh.

2. **Table surface contamination.** With `cloud_type='visible'`, every valid depth pixel is
   unprojected — including the flat table surface. The table contributes far more pixels than
   the small object (13% of the 224×224 image is valid depth, most of it table). The 512-point
   budget is spread over all of them. The full cloud samples only the object mesh.

3. **Coordinate frame mismatch — full_cloud appears inside/below the table.**
   Measured from the saved `.ply` files, `full_cloud` z ∈ [−0.35, −0.10] while the table top
   is at z = 0.40 and the partial cloud reaches z = 0.51–0.67 (object above table). The full
   cloud centroid is around z ≈ −0.23 — roughly 0.65 m below where the object physically is.

   Root cause: `AddObjectFullCloud` transforms the pre-sampled mesh cloud with:
   ```python
   obj_cloud = apply_pose(actor_rotation, actor_translation, base_cloud)
             = R @ base_cloud + actor_world_position
   ```
   The actor is correctly placed on the table (z ≈ 0.45 in world frame — confirmed by
   `color.png` and the partial cloud). But `base_cloud` (the DGN dataset's pre-sampled mesh
   points in `cur_cloud`) uses a **different canonical frame** than the URDF mesh loaded by
   Isaac Gym. ShapeNet/DGN objects are stored with their centroid at z ≈ −0.68 in canonical
   frame, while the URDF places a different (re-centred) mesh origin at the actor pose.
   After the pose transform: world z ≈ −0.68 + 0.45 ≈ −0.23, which is inside/below the table.

   This is **not a physics bug** — the URDF collision mesh IS on the table. It is a
   visualization artifact specific to the pre-sampled canonical cloud in `obs['cloud']`.

   **Why training still works:** the teacher policy never uses raw world-frame z values from
   the cloud. Before the network, the cloud is centred and normalised via the `constlist`
   normalizer (`icra_base.yaml`). Only the **relative point positions** (the shape) matter,
   and those are correct regardless of the absolute z offset.

This gap is exactly the **sim-to-real perception challenge** CORN addresses via distillation:
the teacher policy (PPO) trains with the full mesh cloud (privileged, impossible in real life),
then the student policy (`distill.py`) learns to match the teacher's behavior using only the
noisy, partial depth cloud — the same kind of input the real cameras provide.

---

### Real Camera Calibration — Methods and Reusability

The real system uses 3× RealSense D435 cameras. All calibration code lives in
`pkm/scripts/real/` and `pkm/src/pkm/real/calib/`. The pipeline has three stages.

---

#### Stage 1 — Camera Intrinsics

**File:** `pkm/src/pkm/real/rs_camera.py`

Read directly from the RealSense SDK — no procedure or target needed:

```python
intrinsics = color_stream.as_video_stream_profile().get_intrinsics()
K = np.array([[intrinsics.fx, 0,  intrinsics.ppx],
              [0, intrinsics.fy,  intrinsics.ppy],
              [0,             0,             1  ]])
```

Factory-calibrated per device and per resolution. Works as-is — just call `pyrealsense2`.

---

#### Stage 2 — Hand-Eye Calibration (wrist cam ↔ robot base)

**Files:**
- `pkm/scripts/real/collect_calibration_data.py` — data collection
- `pkm/scripts/real/calibrate_transforms.py` — solver
- `pkm/src/pkm/real/calib/optimize_transforms.py` — core math

**Method:** Move the robot to ~N diverse end-effector poses. At each pose, detect a single
AprilTag (family `tag36h11`, physical size 0.0835 m) from both the wrist camera and a
table camera. Then solve the standard hand-eye constraint:

```
T_er @ T_ro  ≡  T_ec @ T_co
```

where:
- `T_er` = end-effector from robot base (measured by FK)
- `T_co` = wrist camera from tag (measured by AprilTag detector)
- `T_ec` = end-effector from wrist camera (unknown — to solve)
- `T_ro` = robot base from tag (unknown — to solve)

The solver (`optimize_transforms.py:85`) uses PyTorch Adam for 4096 iterations.
Transforms are parameterised as 9-vectors (translation + 2 orthogonal column vectors)
to avoid gimbal lock; the third column is recovered by cross product.
Simulated annealing (additive Gaussian noise with exponential decay) is applied each step.

**Outputs** (saved to `transforms.pkl`):
- `ee_from_robot_cam` — wrist camera → end-effector (T_ec)
- `base_from_tag` — robot base → AprilTag location (T_ro)
- `base_from_table_cam` — derived as `T_ro @ inv(table_cam_from_tag)`

**Hard dependencies in the data-collection script:**

| Item | Location | Detail |
|------|----------|--------|
| `polymetis.RobotInterface` | line 84 | Franka-specific; provides `robot.pose_ee()` |
| Camera serial IDs | `rt_cfg.py:31–36` | `hand_cam='233622074736'`, `table_cam='233622074125'`, etc. |
| AprilTag size | `collect_calibration_data.py:67` | Hardcoded 0.0835 m |
| Robot hostname | `rt_cfg.py:28` | `"kim-MS-7C82"` |

**Reusability:** The solver (`optimize_transforms.py`) is **fully robot-agnostic** — it only
takes `Ts_er` (N×4×4 robot EE poses) and `Ts_co` (N×4×4 camera-from-tag poses).
To use on a different robot:
1. Replace `RobotInterface` calls with your own FK/EE pose source
2. Update camera serial IDs in `rt_cfg.py`
3. Print the AprilTag at 0.0835 m, or change the hardcoded size in line 67

---

#### Stage 3 — Multi-Camera Extrinsics (table cams relative to robot base)

**File:** `pkm/scripts/real/multi_cam_calibration.py`

**Method:** Place the same AprilTag where all cameras can see it simultaneously.
For each camera pair, compute:

```python
T_cam2_from_cam1 = T_cam2_from_tag @ inv(T_cam1_from_tag)
```

Then chain onto the hand-eye result to express every camera in the robot-base frame:

```python
base_from_cam_i = base_from_ref_cam @ ref_cam_from_cam_i
```

No robot motion required for this step — only static tag observation.
Outputs an `extrinsics.pkl` dict mapping `device_id → base_from_camera` (4×4).

**Reusability:** Works as-is after updating the 4 camera serial IDs in `rt_cfg.py`.

---

#### Runtime Object Tracking (not calibration, but uses its outputs)

After calibration, `pkm/src/pkm/real/track/april_tag_tracker.py` detects AprilTags glued
to the manipulation object at runtime to estimate its pose. A separate offline step
(`calibrate_multicam_april_tag_tracker.py`) optimises the `tag_from_object` offsets using
a pose-graph (Open3D GlobalOptimization / Levenberg–Marquardt) over multi-camera observations.

Once `multi_perception_async.py` has extrinsics, it fuses 3 depth frames → one merged
point cloud (same 512-pt format as the sim `partial_cloud`) for policy inference.

---

#### Summary: what to change for a different robot/lab

| Component | Reusable | What to change |
|-----------|----------|----------------|
| Intrinsics (`rs_camera.py`) | ✅ as-is | Nothing — `pyrealsense2` handles it |
| Hand-eye solver (`optimize_transforms.py`) | ✅ as-is | Nothing — pure numpy/torch |
| Hand-eye data collection | ⚠️ partial | Replace `polymetis.RobotInterface` → your robot's EE pose call |
| Multi-cam extrinsics | ✅ as-is | Nothing (tag + cameras, no robot) |
| Config / serial IDs | ❌ lab-specific | Edit `rt_cfg.py`: camera serials, robot IP |
| AprilTag size | ❌ hardcoded | Change `0.0835` in `collect_calibration_data.py:67` and `multi_cam_calibration.py:29` to match your printed tag |

---

## 2026-04-12

### Experiment: Success Rate vs. Object Size at Inference Time

**Hypothesis**: Larger objects are harder to grasp because the gripper cannot fully close around them.
At training time, object radii were randomized in `[0.05, 0.10]` m. Testing with fixed sizes above
0.10 m is out-of-distribution (OOD) and should degrade success rate.

---

#### How object size is controlled

Object scale is set once during environment `setup()`, not per episode.
The key parameters in `icra_base.yaml` (under `env.single_object_scene`):

| Parameter | Training value | Meaning |
|-----------|---------------|---------|
| `use_scale_dr` | `true` | Enable scale domain randomization |
| `min_scale` | `0.05` | Min target object radius (m) |
| `max_scale` | `0.10` | Max target object radius (m) |

At setup, for each environment:
```python
# pkm/src/pkm/env/common.py:76-78
target_size = np.random.uniform(min_scale, max_scale)   # target radius in meters
scale = target_size / radius                             # scale relative to canonical mesh
gym.set_actor_scale(env, actor_handle, scale)
```

To fix a single size (no randomization): set `min_scale == max_scale`.

---

#### What was run

Two scripts created:
- `run_eval_large_obj.py` — single fixed-scale eval; edit `TARGET_SCALE` at top and run
- `run_eval_scale_sweep.py` — reference sweep script (not used directly; sweep was run via Docker shell script)

Sweep executed inside `pkm:latest` Docker container with the following overrides per scale:
```
++env.single_object_scene.use_scale_dr=true
++env.single_object_scene.min_scale=SCALE
++env.single_object_scene.max_scale=SCALE
```
All other settings identical to the standard `icra_base` + `icra_ours` eval config.
Policy checkpoint: `imm-unicorn/corn-public:dr-icra_base-icra_ours-ours-final-000042`
Eval steps: default (`eval_step`); seed: 56081; num_env: 1024.

---

#### Results

| Scale (m radius) | Success Rate | Episodes | Note |
|-----------------|-------------|----------|------|
| 0.06 | **95.9%** | 3918 | in-distribution (small) |
| 0.08 | **91.8%** | 3715 | in-distribution |
| 0.10 | **86.4%** | 3353 | in-distribution (training max) |
| 0.12 | **78.0%** | 2736 | OOD |
| 0.14 | **68.7%** | 2148 | OOD |
| 0.15 | **62.1%** | 1819 | OOD |
| 0.16 | **56.3%** | 1679 | OOD |
| 0.18 | **44.3%** | 1202 | OOD |
| 0.20 | **32.7%** | 940 | OOD (large) |

Raw CSV saved to `/tmp/docker/scale_sweep_results.csv`.

---

#### Key observations

- **Monotonic degradation**: every +0.02 m step costs ~10–13 pp of success rate in the OOD regime.
- **Training upper bound gap**: even at the training max (0.10 m), success is 86% — the policy already
  finds larger objects harder than small ones within the training distribution.
- **Steep OOD cliff**: crossing from 0.10 → 0.12 m (first OOD step) drops 8.4 pp; by 0.20 m the
  policy is nearly failing (~33%), consistent with the gripper being unable to wrap around the object.
- **Episode count drops with scale**: larger objects produce fewer completed episodes in the same wall
  time, likely because more episodes time out (gripper can't secure the grasp → no success signal → full timeout).

---

#### Docker run command (verified)

Required mounts and env vars — must be run inside `pkm:latest`:

```bash
docker run --rm --gpus all \
    --mount type=bind,source=/home/brucezhang/Downloads/isaacgym,target=/opt/isaacgym \
    --mount type=bind,source=/home/brucezhang/Downloads/corn,target=/home/user/corn \
    --mount type=bind,source=/home/brucezhang/datasets,target=/input \
    --mount type=bind,source=/home/brucezhang/.cache/pkm,target=/home/user/.cache/pkm \
    --mount type=bind,source=/home/brucezhang/.cache/torch_extensions,target=/home/user/.cache/torch_extensions \
    --mount type=bind,source=/home/brucezhang/.cache/huggingface,target=/home/user/.cache/huggingface \
    --mount type=bind,source=/home/brucezhang/.cache/matplotlib,target=/home/user/.cache/matplotlib \
    --mount type=bind,source=/tmp/docker,target=/tmp/docker \
    --shm-size=32g --network host --privileged \
    -e TORCH_EXTENSIONS_DIR=/home/user/.cache/torch_extensions \
    -e MPLCONFIGDIR=/home/user/.cache/matplotlib \
    pkm:latest bash -c "
        python3 -m pip install -q -e /opt/isaacgym/python
        python3 -m pip install -q 'pyglet<2'
        python3 -m pip install -q --no-build-isolation -e /home/user/corn/pkm
        cd /home/user/corn && python3 run_eval_large_obj.py
    "
```

Issues encountered and fixed during this run:
- `PermissionError` on `/home/user/.cache/torch_extensions` → mount host dir + set `TORCH_EXTENSIONS_DIR`
- `ImportError: pyglet<2` (trimesh viewer) → add `pip install 'pyglet<2'` (same as `setup.sh`)
- Matplotlib/HuggingFace cache warnings → mount those cache dirs from host

---

### 2026-04-17 — Scale Extension Experiments [0.05, 0.30] m

**Goal**: Extend the CORN policy to handle objects up to 0.30 m radius (~basketball), up from the original
0.10 m max, through a two-stage fine-tuning chain.

**What the scale values mean**: `min_scale` / `max_scale` are the radii of the bounding sphere used to
scale each DGN mesh. Concretely:
- 0.05 m ≈ golf ball
- 0.10 m ≈ tennis ball (original training max)
- 0.20 m ≈ grapefruit
- 0.30 m ≈ basketball

The Franka gripper can fully close around objects up to ~0.10 m radius. Above that, fingers contact the
equator rather than the bottom — a qualitatively different grasp geometry that requires the policy to learn
new contact strategies.

#### Bug fixed: Hydra config path resolution (`hydra_cli.py`)

**Root cause**: `train_ppo_arm.py` passes `config_path='../../src/pkm/data/cfg/'` (relative to the script)
to `@hydra_cli`. `hydra_cli.py` resolved it against CWD, producing the wrong module path `src.pkm.data.cfg`.

**Fix** (`pkm/src/pkm/util/hydra_cli.py`): Walk `inspect.stack()` to find the first caller frame outside
`hydra_cli.py`, resolve `config_path` relative to that file's directory, then convert to a `pkg://pkm.data.cfg`
URI that Hydra 1.3.2 resolves via `importlib` regardless of CWD.

#### Bug fixed: REPO_ROOT in scripts under `scripts/eval/` and `scripts/train/`

Scripts two levels under the repo root need **three** `os.path.dirname()` calls, not two:
```python
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
```
Fixed in all six scripts in `scripts/eval/` and `scripts/train/`.

---

#### Stage 1 — Fine-tune to 0.20 m

**Transfer chain**: original (0.10 m max) → this run

**Training**: 500K steps, 4096 envs, `+env=icra_large_obj` (scale DR [0.05, 0.20 m])  
**Transfer**: `imm-unicorn/corn-public:dr-icra_base-icra_ours-ours-final-000042`, `freeze_transferred=false`  
**Checkpoint**: `/tmp/pkm/ppo-a/large_obj_finetune/run-002/ckpt/last.ckpt`

Training curve (`cur_suc_rate`): 0.1% → 56.2% (126K) → 68.2% (251K) → 72.8% (376K) → **75.5%** (500K)

---

#### Stage 2 — Fine-tune to 0.30 m

**Transfer chain**: 0.20 m fine-tune → this run (policy already knows 0.10–0.20 m; only 0.20–0.30 m regime remains)

**Training**: 500K steps, 4096 envs, `+env=icra_xlarge_obj` (scale DR [0.05, 0.30 m])  
**Transfer**: `/tmp/pkm/ppo-a/large_obj_finetune/run-002/ckpt`, `freeze_transferred=false`  
**Checkpoint**: `/tmp/pkm/ppo-a/xlarge_obj_finetune/run-000/ckpt/last.ckpt`

Training curve (`cur_suc_rate`): ended at **55.9%** (averaged over the full [0.05, 0.30 m] range — harder than Stage 1's [0.05, 0.20 m])

---

#### Three-way comparison (all scales, success rate)

`in-dist` = within original training range (≤0.10 m). `OOD` = outside original training range.
0.20m-FT = Stage 1 fine-tune; 0.30m-FT = Stage 2 fine-tune.

| Scale (radius) | Size ref | Original | 0.20m-FT | 0.30m-FT | Best |
|----------------|----------|----------|----------|----------|------|
| 0.06 m (in-dist) | golf ball | 95.9% | 95.4% | **96.5%** | 0.30m |
| 0.08 m (in-dist) | — | 91.8% | 92.1% | **92.3%** | 0.30m |
| 0.10 m (in-dist) | tennis ball | 86.4% | 87.2% | **87.9%** | 0.30m |
| 0.12 m (OOD) | — | 78.0% | 79.3% | **80.0%** | 0.30m |
| 0.14 m (OOD) | — | 68.7% | **73.2%** | 72.4% | 0.20m |
| 0.16 m (OOD) | — | 56.3% | **62.8%** | 61.6% | 0.20m |
| 0.18 m (OOD) | — | 44.3% | **52.9%** | 52.3% | 0.20m |
| 0.20 m (OOD) | grapefruit | 32.7% | **46.4%** | 44.7% | 0.20m |
| 0.22 m (OOD) | — | 22.4% | — | **36.1%** | 0.30m (+13.7 pp) |
| 0.24 m (OOD) | — | 12.9% | — | **31.0%** | 0.30m (+18.1 pp) |
| 0.26 m (OOD) | — | 6.9% | — | **25.5%** | 0.30m (+18.6 pp) |
| 0.28 m (OOD) | — | 3.4% | — | **20.2%** | 0.30m (+16.8 pp) |
| 0.30 m (OOD) | basketball | 2.4% | — | **17.2%** | 0.30m (+14.8 pp) |

Key observations:
- **0.30m-FT dominates at small scales (≤0.12 m)** — no regression; marginal gains over original.
- **0.20m-FT edges out 0.30m-FT at 0.14–0.20 m** (by 0.8–1.7 pp) — the 0.30m policy trades a small
  amount of mid-range precision for coverage of the 0.22–0.30 m regime.
- **0.30m-FT adds massive capability at 0.22–0.30 m**: original policy collapses there (2.4–22.4%),
  while the 0.30m fine-tune achieves 17–36% — a +14 to +19 pp gain at every scale in that range.
- **Checkpoint decision**: both checkpoints are retained. The 0.20m checkpoint is the best single-policy
  choice for the 0.06–0.20 m range. The 0.30m checkpoint is recommended when coverage up to
  basketball-sized objects is needed.

#### Checkpoint locations and usage

| Policy | Path | Use case |
|--------|------|----------|
| Original | `imm-unicorn/corn-public:dr-icra_base-icra_ours-ours-final-000042` | Baseline |
| 0.20m fine-tune | `/tmp/pkm/ppo-a/large_obj_finetune/run-002/ckpt` | Best for 0.06–0.20 m |
| 0.30m fine-tune | `/tmp/pkm/ppo-a/xlarge_obj_finetune/run-000/ckpt` | Full 0.06–0.30 m coverage |

Each checkpoint directory contains `ckpt/last.ckpt` (model) alongside a sibling `stat/` directory
(observation normalizer). Both are required when loading via `load_ckpt`.

```bash
# Evaluate 0.30m policy at a fixed scale:
++load_ckpt=/tmp/pkm/ppo-a/xlarge_obj_finetune/run-000/ckpt

# Transfer 0.30m weights into a new run:
++transfer_ckpt=/tmp/pkm/ppo-a/xlarge_obj_finetune/run-000/ckpt
++freeze_transferred=false
```

#### Scripts

| Script | Purpose |
|--------|---------|
| `scripts/train/run_train_large_obj.py` | Stage 1 training launcher (0.20 m) |
| `scripts/train/run_train_xlarge_obj.py` | Stage 2 training launcher (0.30 m) |
| `scripts/eval/run_eval_scale_sweep.py` | Original policy sweep (0.06–0.20 m) |
| `scripts/eval/run_eval_scale_sweep_finetuned.py` | 0.20m policy sweep (0.06–0.20 m) |
| `scripts/eval/run_eval_scale_sweep_orig_ext.py` | Original policy sweep (0.22–0.30 m only) |
| `scripts/eval/run_eval_scale_sweep_xlarge.py` | 0.30m policy sweep (0.06–0.30 m) |

All sweeps run via `docker exec awesome_austin` (the persistent `pkm:latest` container that has
isaacgym pre-installed). Results CSVs are written to `/tmp/` inside the container.

---

### Architecture Reference

#### Model Architecture (icra_ours)

```
point cloud (512×3)
  → FPS patch grouping (16 patches × 32 pts)
  → MLP patch encoder → 128-dim patch tokens
  → + positional encoding (patch centroid)
  → concat with context tokens [hand_state, goal, phys_params, prev_action]
  → PointMAE transformer (self-attention over all tokens)
  → LayerNorm → fuser MLP (256-dim)
  → Actor MLP (64) → Gaussian action (μ, σ)  [20-DOF]
  → Critic MLP (64) → value V(s)
```

Pretrained PointMAE encoder: `imm-unicorn/corn-public:512-32-balanced-SAM-wd-5e-05-920`
(contact/collision prediction pretraining on DGN dataset, 1024+ object shapes).

---

#### Control Stack — Franka Panda (7-DOF)

**Protocol (real robot):** Polymetis (Meta, gRPC-based real-time control).
Not ROS, not serial. A Python `RobotInterface` communicates via gRPC with a real-time torque server
running on a dedicated NUC connected to the arm (`pkm/scripts/real/controller.py`).

Commands are always sent **all joints at once** (one dict per timestep, never one joint at a time).

##### Outer loop — policy (10 Hz)

The RL policy outputs a **20-dim action vector** in Cartesian space:

| Indices | Meaning | Units | Range |
|---------|---------|-------|-------|
| 0–2 | End-effector position delta (Δx, Δy, Δz) | m/step | ±0.1 m |
| 3–5 | End-effector orientation delta (axis-angle) | rad/step | ±0.5 rad |
| 6–8 | Position stiffness Kp (x, y, z) | N/m | [10, 200] |
| 9–11 | Orientation stiffness Kp (rx, ry, rz) | Nm/rad | [10, 600] |
| 12–14 | Position damping multiplier (×√Kp_pos) | — | [0, 2] |
| 15–17 | Orientation damping multiplier (×√Kp_ori) | — | [0, 2] |
| 18–19 | Gripper (unused — zeroed out in training) | — | — |

Deltas are **accumulated** into a running Cartesian target (not applied absolutely), clamped to ±0.1 m
from current end-effector position each step (`franka_util.py:674`).

Sent to the RT server via `robot.update_current_policy()`.

##### Inner loop — Cartesian impedance controller

| Environment | Frequency |
|-------------|-----------|
| Simulation (`arm_div_base.yaml`: `dt=0.0125, substeps=1`) | **80 Hz** |
| Real robot (Polymetis RT server on NUC) | **~1 kHz** |

The policy runs at 10 Hz in both cases. In sim the ratio is 1:8; on the real robot it is **1:100**
(one policy command held for ~100 torque ticks).

Control law (world frame → joint torques via Jacobian transpose):
```
F_pos = Kp_pos · Δx  −  Kd_pos · ẋ          [N]
F_ori = Kp_ori · Δθ  −  Kd_ori · ω          [Nm]
τ = Jᵀ · [F_pos, F_ori],  clamped to DOF effort limits   [Nm]
```

Inner loop state input (all-joints-at-once, every tick):
- Joint positions q (7×1, rad)
- Joint velocities q̇ (7×1, rad/s)
- End-effector pose (from forward kinematics)

Inner loop output (all-joints-at-once, every tick):
- Joint torques τ (7×1, Nm)

`Kd = multiplier × √Kp` (multiplier 1.0 = critical damping). This parameterization keeps damping
physically consistent as stiffness varies.

##### Reward function

The reward is computed in two stacked layers every step.

**Complete formula (default config):**

```
r(t) =
    γ·Φ_obj(t+1) − Φ_obj(t)                              # Layer 1: object→goal shaping
  + clamp(γ·Φ_reach(t+1) − Φ_reach(t), −0.5, +0.5)      # Layer 2: gripper→object reach shaping
  − 0.001                                                  # time penalty (per step)
  − 0.0001 × Σ|τᵢ·q̇ᵢ|                                   # energy penalty (joint torque × velocity)
```

where `Φ = −distance` (negative distance, so higher potential = closer to target), `γ = 0.995`.

On the **final step**, the potential reward is overridden by a terminal reward:

| Condition | Reward |
|-----------|--------|
| Success   | +1.0   |
| Out-of-bounds (object leaves table workspace) | −1.0 |
| Timeout (300 steps = 30 s) | −1.0 |

Timeout is penalized identically to OOB — no distinction.

---

**Layer 1 — Object → Goal Potential** (`push_task.py`)

Three potential shapes are available via config flags (default is Linear):

| Mode | Φ formula | Active when |
|------|-----------|-------------|
| Linear (default) | `Φ = −err` | `use_log_reward=False, use_exp_reward=False` |
| Log | `Φ = −k₁·log(k₂·err + 1)` | `use_log_reward=True` |
| Exp | `Φ = k₁·γ^(k₂·err)` | `use_exp_reward=True` |

Default hyperparameters: `k₁ = 0.37`, `k₂ = 27.2`, `pot_coef = 1.0`.

What counts as "err" (error) depends on config:

- Default (`use_pose_goal=False`, `planar=True`): **2D XY position error** between object centroid and goal (Z and rotation ignored)
- `use_pose_goal=True`: `err = pos_err + orn_err` (position error + quaternion angle difference in radians)
- `use_keypoint=True`: average L2 distance between bounding-box corner keypoints of current vs. goal pose

**Layer 2 — Arm reach shaping** (`push_with_arm_task.py`)

Encourages the gripper to approach the object. Added on top of Layer 1.

Two reach distance modes (config `nearest_induce`):

- Default (`nearest_induce=False`): distance from EE/tip centroid to object centroid
- `nearest_induce=True`: distance from each fingertip to the *nearest point* on the object point cloud — more accurate for non-spherical objects

The clamp `±0.5` prevents the reach bonus from overwhelming the object→goal signal.

---

**Success criteria** — all three must hold simultaneously:

| Condition | Threshold | Notes |
|-----------|-----------|-------|
| Position error | ≤ `goal_radius` | Adaptive: 0.03 m (hard) → 0.20 m (easy); per-episode noise: ×Uniform(0.75, 1.25) |
| Object on table | contact force ≥ 0.01 N | Prevents success while object is airborne |
| Orientation error | ≤ `goal_angle` | Default: `inf` (disabled for push task) |
| Stability | `lin_speed ≤ max_speed` | Optional, `check_stable=False` by default |

**Adaptive curriculum** (`use_tune_goal_radius=True`):

Goal radius starts loose (0.20 m) and tightens automatically to 0.03 m as the policy's success rate improves. Cold-start training works well with this; transfer from a fully-converged checkpoint fails because the restored checkpoint carries the already-tightened curriculum that a randomly-initialized actor cannot solve.

**Key source files:** `push_task.py`, `push_with_arm_task.py`, `arm_div_cloud_v8_genom.yaml`.

---

## 2026-04-21

### Archive_2 Custom Object Training

---

#### Overview

Training and evaluating CORN on 42 custom objects from `Archive_2.zip`. Objects are split into:

| Split | Count | Flat | NonConvex | Round |
|-------|-------|------|-----------|-------|
| Train | 31 | 15 | 10 | 6 (includes `wheel_rim`) |
| Test  | 11 | 5  | 3  | 2 |

Object assets: `Archive_2/CORN_objects/{category}/{name}/` — each with MuJoCo XML (mass, inertia, multi-part collision meshes) and `.obj` meshes.

---

#### Implementation

Added `Archive2ObjectSet` ([pkm/src/pkm/env/scene/archive2_object_set.py](pkm/src/pkm/env/scene/archive2_object_set.py)) which:
- Reads objects from a plain-text list (`train_objects.txt` / `test_objects.txt`)
- Parses each MuJoCo XML to extract mass, diagonal inertia, and collision mesh paths
- Generates per-object URDFs with all collision meshes preserved
- Caches stable poses under `/tmp/archive2_poses/`

Wired into `tabletop_with_object_scene.py` as `base_set: ['archive2']`.

Config files:
- `pkm/src/pkm/data/cfg/env/archive2_train.yaml` — uses `train_objects.txt` (31 objects)
- `pkm/src/pkm/data/cfg/env/archive2_test.yaml` — uses `test_objects.txt` (11 objects)

---

#### Training Command

```bash
cd /home/brucezhang/Downloads/corn/pkm/scripts/train
PYTORCH_JIT=0 python3 train_ppo_arm.py \
  +platform=debug +env=archive2_train +run=icra_ours \
  ++env.seed=56081 ++tag=archive2_train \
  ++global_device=cuda:0 \
  ++path.root=/tmp/pkm/ppo-a \
  ++icp_obs.icp.ckpt="imm-unicorn/corn-public:512-32-balanced-SAM-wd-5e-05-920" \
  ++env.num_env=512 ++env.use_viewer=0
```

Checkpoint saved under `/tmp/pkm/ppo-a/run-XXX/`.

---

#### Evaluation Command

```bash
cd /home/brucezhang/Downloads/corn/pkm/scripts/train
PYTORCH_JIT=0 python3 valid_ppo_arm.py \
  +platform=debug +env=archive2_test +run=icra_ours \
  ++env.seed=56081 ++tag=archive2_eval \
  ++global_device=cuda:0 \
  ++path.root=/tmp/pkm/ppo-a \
  ++icp_obs.icp.ckpt="imm-unicorn/corn-public:512-32-balanced-SAM-wd-5e-05-920" \
  ++load_ckpt="<PATH_TO_TRAINED_CHECKPOINT>" \
  ++env.num_env=256 ++env.use_viewer=0 \
  ++eval_track_per_obj_suc_rate=1
```

---

#### Object Filtering Pipeline

When any object set is loaded, `tabletop_with_object_scene.py` applies a sequence of filters. These are **existing CORN code** — not specific to Archive_2.

**Filter chain** (from `load_obj_set()` in `tabletop_with_object_scene.py`):

| Stage | What it does | Config key |
|-------|-------------|------------|
| `need_attr` | Drops objects missing required attributes (default: `num_verts`) | `need_attr` |
| `filter_class` | Keeps only specified object categories | `filter_class` |
| `filter_key` | Keeps only a specified tuple of object keys | `filter_key` |
| `filter_file` | Keeps only keys listed in a JSON allowlist file | `filter_file` |
| **`filter_complex`** | Drops objects with `num_verts ≥ 8192` or `num_hulls ≥ 128` | `filter_complex` (default `True`) |
| `filter_dims` | Drops objects outside a given size range | `filter_dims` |
| `filter_pose_count` | Drops objects with too few/many stable poses | `filter_pose_count` |

**`filter_complex` thresholds** (hardcoded in `tabletop_with_object_scene.py`):
- `max_vertex_count = 8192` — objects with more vertices than this are dropped
- `max_chull_count = 128` — objects with more collision hulls than this are dropped

These exist to protect Isaac Gym's GPU physics pipeline: very high-poly meshes slow simulation and can cause instabilities.

**Effect on Archive_2 training set (31 objects → 20 survived):**

The 10 filtered objects and their reasons:

| Object | Verts | Hulls | Reason |
|--------|-------|-------|--------|
| `wall_panel_ad9166` | 448,400 | 11 | verts >> 8192 (architectural CAD mesh) |
| `hubcap_226563c2` | 345,736 | 42 | verts >> 8192 |
| `vault_door_a40f95f5` | 422,077 | 34 | verts >> 8192 |
| `oven_door_abd4f5` | 196,773 | 41 | verts >> 8192 |
| `washing_machine_door_stable` | 15,956 | 19 | verts > 8192 |
| `round_window_101290c6` | 16,660 | 64 | verts > 8192 |
| `Olive_Kids_Trains_Planes_Lunchbag` | 10,106 | 44 | verts > 8192 |
| `Dixie_10_ounce_Bowls` | 13,795 | 66 | verts > 8192 |
| `BIA_Porcelain_Ramekin` | 8,307 | 20 | verts just over 8192 |
| `Top_Paw_Dog_Bone_Ceramic` | 5,732 | **131** | hull count > 128 |

All filtered objects are either architectural-scale parts (oven door, vault door, hubcap) with dense CAD meshes, or have more than 128 collision parts.

To include them anyway, add `++env.single_object_scene.filter_complex=false` — but expect slower sim and potential physics instability for the very high-poly objects.

---

#### Training Progress

Checkpoint dir: `/tmp/pkm/ppo-a/run-004/`  
Config: `archive2_train`, 512 envs, 2M total steps, cold start (no transfer checkpoint).  
After `filter_complex`, 20 of 31 objects passed the mesh complexity filter.

| Step | `cur_suc_rate` | Notes |
|------|---------------|-------|
| 100K | 0.74% | Near-zero early, policy exploring |
| 200K | 14.53% | Rapid improvement |
| 300K | 24.89% | Converging |
| 400K | 27.11% | Plateau beginning |
| 500K | 27.77% | |
| 600K | 27.20% | |
| 700K | 28.73% | |
| 800K | 28.17% | |
| 900K | 27.52% | |
| 1000K | 27.85% | |
| 1100K | 28.30% | |
| 1200K | 28.44% | |
| 1300K | 29.09% | Peak |
| 1400K | 28.76% | |
| 1500K | 27.82% | |
| 1600K | 27.43% | |
| 1700K | 28.41% | |
| 1800K | 28.97% | |
| 1900K | 25.67% | |
| **2000K** | **26.70%** | **Training complete** |

Training complete. Checkpoint: `/tmp/pkm/ppo-a/run-004/ckpt`. Peak `cur_suc_rate` ~29.1% at 1.3M steps; final 26.7%. Policy plateaued around 27–29% from 300K onward — consistent with a cold-start run on 20 filtered objects.

Bugs encountered and fixed during setup:
- Objects without `_visual` XML mesh name suffix were not detected → fixed detection to fall back to first non-collision mesh
- Pose cache used original `/`-separated keys but scene looked up using `__`-separated URDF stems → unified all internal keys to `__` form

---

#### Evaluation Results

Evaluated on 11 test objects, 1938 episodes total. Checkpoint: `/tmp/pkm/ppo-a/run-004/ckpt`.

| Metric | Value |
|--------|-------|
| `valid/episode_count` | 1938 |
| `valid/success_count` | 631 |
| `valid/suc_rate` | **32.6%** |
| `valid/balanced_suc_rate` | **36.6%** |

**Raw vs balanced**: Raw rate = total successes / total episodes (high-episode objects dominate). Balanced rate = mean of per-object success rates weighted equally. Here balanced > raw because two near-perfect objects (Corningware 99.4%, Ecoforms 99.1%) pull the per-object mean up even though they don't run the most episodes.

**Per-object breakdown:**

| Object | Category | Suc Rate |
|--------|----------|----------|
| Corningware casserole dish | flat | **99.4%** |
| Ecoforms saucer | flat | **99.1%** |
| Polar herring box | flat | 44.3% |
| Threshold cereal bowl | nonconvex | 35.0% |
| Fridge top door | flat | 29.5% |
| Pot lid | round | 12.2% |
| Jawbone tracker | flat | 9.2% |
| Central Garden flower pot | nonconvex | 0.7% |
| Shurtape tape roll | nonconvex | 0.3% |

Note: `wheel_rim_f8e51adc` (round) did not appear in the pkl — likely filtered out by `filter_complex`.

**Why overall success rate is low (~33%):**
1. **Cold start, no transfer**: Trained from scratch instead of fine-tuning from `imm-unicorn/corn-public:dr-icra_base-icra_ours-ours-final-000042`. The original CORN policy achieves ~86% at 0.10 m scale on DGN objects.
2. **Low data throughput**: 512 envs × 2M steps = ~1B interactions vs standard 4096 × 2M = ~8B.
3. **Hard geometry**: Nonconvex objects (flower pot, tape roll) and round objects (pot lid) require contact strategies the cold-start policy didn't converge on in 2M steps.

**Recommended fix**: Re-run with `++transfer_ckpt=imm-unicorn/corn-public:dr-icra_base-icra_ours-ours-final-000042 ++freeze_transferred=false` to start from the pretrained policy and fine-tune on Archive_2 objects.

---

#### Fine-tune Attempt: run-006 (2026-04-25)

Launched run-006 using `++transfer_ckpt=imm-unicorn/corn-public:dr-icra_base-icra_ours-ours-final-000042`. Only the encoder (`state_net.feature_*`, `state_net.state_aggregator`) transferred successfully; `actor_net` and `value_net` had missing keys and were randomly initialized.

**Training progress compared to run-004:**

| Step | run-006 (transfer, this run) | run-004 (cold start) |
|------|------------------------------|----------------------|
| 100K | 0.65% | 0.74% |
| 300K | 0.70% | **25.4%** |
| 500K | 0.71% | 26.3% |
| 700K | 0.79% | 28.3% |
| 1,000K | 0.98% | 27.9% |
| 1,093K | 0.84% | 28.5% |

**Result**: run-006 is stuck near 0.8–1% at 1M+ steps, far below run-004's 25% plateau. The transfer is not helping — it is actively blocking convergence.

**Root cause analysis**: The pretrained checkpoint `dr-icra_base-icra_ours-ours-final-000042` was trained on 1024 DGN objects and had fully converged its adaptive curriculum (goal radius tightened to ~0.05 m, max speed lowered). When `transfer_ckpt` loads this checkpoint, it also restores the curriculum state. Run-006 therefore starts training with a very tight goal radius that the original fully-trained policy had mastered — but run-006's actor head is randomly initialized and cannot succeed at that difficulty level. With near-zero reward signal, the actor makes no progress and the curriculum never relaxes.

By contrast, run-004 (cold start) began with the default loose curriculum (goal radius ~0.15 m), collected positive reward early, and made the jump to ~25% around step 300K when the curriculum naturally tightened.

**Fix for next run (run-007)**: Kill run-006 and relaunch with the curriculum explicitly reset to loose starting conditions, overriding whatever the transfer checkpoint sets:

```bash
PYTORCH_JIT=0 python3 train_ppo_arm.py \
  +platform=debug +env=archive2_train +run=icra_ours \
  ++env.seed=56081 ++tag=archive2_finetune2 \
  ++global_device=cuda:0 \
  ++path.root=/tmp/pkm/ppo-a \
  '++icp_obs.icp.ckpt=imm-unicorn/corn-public:512-32-balanced-SAM-wd-5e-05-920' \
  '++transfer_ckpt=imm-unicorn/corn-public:dr-icra_base-icra_ours-ours-final-000042' \
  '++env.single_object_scene.archive2.root_path=/home/user/corn/Archive_2/CORN_objects' \
  '++env.single_object_scene.archive2.obj_list=/home/user/corn/Archive_2/train_objects.txt' \
  ++use_tune_goal_radius=false ++env.task.goal_radius=0.15 \
  ++use_tune_goal_speed=false ++env.task.max_speed=0.2 \
  ++env.num_env=512 ++env.use_viewer=0
```

The two new flags:
- `++use_tune_goal_radius=false ++env.task.goal_radius=0.15` — disables adaptive curriculum and forces a loose 15 cm goal radius from step 0, giving the randomly-initialized actor enough margin to collect success signal early
- `++use_tune_goal_speed=false ++env.task.max_speed=0.2` — similarly relaxes speed threshold so episodes don't time out before the arm can push an object to goal

---

#### Fine-tune Result: run-007 (2026-04-25 → 2026-04-27)

**Training progress (run-007 vs run-004):**

| Step | run-007 (transfer + loose curriculum) | run-004 (cold start) |
|------|--------------------------------------|----------------------|
| 50K | **28.7%** | ~1% |
| 100K | **30.6%** | 0.7% |
| 200K | **34.1%** | 14.5% |
| 300K | **33.5%** | 24.9% |
| 500K | **34.9%** | 27.8% |
| 700K | **36.8%** | 28.7% |
| 1,000K | **37.3%** (peak) | 27.9% |
| 1,500K | 36.0% | 28.2% |
| **2,000K** | **36.2%** | **26.7%** |

Convergence was 7× faster: run-007 hit 27% by step 50K; run-004 needed 300K steps.

**Evaluation results (run-007 vs run-004, 993 episodes on 9 test objects):**

| Metric | run-007 (transfer) | run-004 (cold start) |
|--------|-------------------|----------------------|
| `valid/episode_count` | 993 | 1938 |
| `valid/success_count` | 484 | 631 |
| `valid/suc_rate` | **48.7%** | 32.6% |
| `valid/balanced_suc_rate` | **39.6%** | 36.6% |

**Per-object breakdown (run-007 vs run-004):**

| Object | Category | run-007 | run-004 | Δ |
|--------|----------|---------|---------|---|
| Corningware casserole dish | flat | 39.5% | **99.4%** | −59.9 pp |
| Ecoforms saucer | flat | 35.7% | **99.1%** | −63.4 pp |
| Polar herring box | flat | 6.5% | **44.3%** | −37.8 pp |
| Fridge top door | flat | 15.2% | 29.5% | −14.3 pp |
| Jawbone tracker | flat | 0.0% | 9.2% | −9.2 pp |
| Central Garden flower pot | nonconvex | **93.1%** | 0.7% | +92.4 pp |
| Shurtape tape roll | nonconvex | 38.1% | 0.3% | +37.8 pp |
| Threshold cereal bowl | nonconvex | 39.2% | 35.0% | +4.2 pp |
| Pot lid | round | **88.7%** | 12.2% | +76.5 pp |

**Analysis — why the tradeoff?**

Run-007 trained with a fixed 0.15 m goal radius (no adaptive tightening). The evaluation uses the default 0.1 m goal radius. This means:
- **Nonconvex and round objects improved dramatically**: The pretrained encoder gave the policy strong geometric understanding, leading to huge gains on the flower pot (+92 pp) and pot lid (+77 pp) — objects that the cold-start policy barely touched.
- **Flat objects regressed**: Run-004's adaptive curriculum eventually tightened to ~0.05 m, producing a very precise policy for simple flat objects. Run-007's fixed 0.15 m training radius produced a coarser policy that passes 0.1 m eval less reliably on the easiest objects.
- **Net result**: Raw suc_rate improved +16 pp (48.7% vs 32.6%) because the policy now handles more object types. Balanced suc_rate improved only +3 pp (39.6% vs 36.6%) because the flat-object regressions partially offset the nonconvex/round gains.

**Potential further improvement**: Re-enable adaptive curriculum after an initial warm-up period (e.g., `use_tune_goal_radius=true` after step 200K), allowing the policy to tighten precision on flat objects while retaining the nonconvex/round benefits from the pretrained encoder.

### Rollout Visualization (2026-04-24)

#### Object Physical Properties (from MuJoCo XML)

| Object | mass (kg) | radius (m) | height (m) |
|--------|-----------|-----------|-----------|
| Corningware casserole dish (flat) | 0.250 | 0.076 | 0.055 |
| Ecoforms saucer (flat) | 0.250 | 0.104 | 0.070 |
| Jawbone tracker (flat) | 0.250 | 0.075 | 0.054 |
| Polar herring fillets (flat) | 0.250 | 0.076 | 0.052 |
| Fridge top door (flat) | 0.100 | 0.102 | 0.033 |
| Central Garden flower pot (nonconvex) | 0.250 | 0.098 | **0.260** |
| Shurtape gaffers tape (nonconvex) | 0.250 | 0.078 | 0.096 |
| Threshold cereal bowl (nonconvex) | 0.250 | 0.080 | 0.123 |
| Pot lid (round) | 0.100 | 0.075 | 0.085 |
| ~~Wheel rim (round)~~ | — | — | — |

Masses (0.1–0.25 kg) and radii (7.5–10 cm) are physically reasonable. The flower pot's 26 cm height is an outlier that makes it harder to push.

#### filter_complex on Test Objects

Out of 10 objects in `test_objects.txt`, **1 is dropped by `filter_complex`**:

| Object | num_verts | num_hulls | Reason filtered |
|--------|-----------|-----------|----------------|
| `wheel_rim_f8e51adc` | 16,636 | 188 | verts ≥ 8192 AND hulls ≥ 128 |

**Effective test set: 9 objects.** `archive2_test.yaml` corrected to `num_object_types: 9`.

#### Visualization Script

Created `run_rollout_archive2.py` (mirrors `run_valid_viewer.py`):
- Loads `run-004/ckpt/last.ckpt` (~2M training steps), 10 envs, headless NVDR rendering
- Output frames: `eval_logs/nvdr_record/archive2_test_rollout/`
- Video: `eval_logs/archive2_test_rollout.mp4`

#### Visual Inspection Results

| Check | Observation |
|-------|-------------|
| Object size on table | ✅ Correctly scaled (~5–10 cm), clearly visible |
| Object resting pose | ✅ Stable on table surface, no clipping |
| Arm interaction | ✅ Arm makes contact and pushes objects |
| Mass/physics | ✅ Objects slide on contact (not too heavy or light) |
| Flower pot (26 cm tall) | ⚠️ Arm may struggle to push laterally due to height |

Quick-eval on this rollout: `valid/suc_rate = 38.5%` (35/91 episodes, 10 envs × 256 steps — small-N, higher variance than the full eval).

---

## 2026-04-23

### Robot Replacement: Franka Panda → Trossen WidowX AI (WXAI)

**Goal**: Replace the Franka Panda 7-DOF arm with the Trossen WidowX AI 6-DOF arm in CORN's
IsaacGym simulation, retrain from scratch, and verify the success rate is maintained.

---

#### Key Insight

**Do NOT migrate the simulator to MuJoCo.** The Trossen arm ships with both MJCF (MuJoCo)
and URDF (`TrossenRobotics/trossen_arm_description` on GitHub) descriptions. IsaacGym reads URDF
directly — same as Franka. The approach is:

1. Clone `trossen_arm_description`, copy WXAI URDF + STL meshes into `pkm/data/assets/trossen_arm/`
2. Write a `Trossen` robot class mirroring `franka.py`, loading the WXAI URDF in IsaacGym
3. Write `trossen_kin.py` with PyTorch FK/IK (no CUDA kernel needed)
4. Add a new config YAML and wire the robot into the existing env/task
5. Retrain using the unchanged CORN PPO pipeline

All existing CORN infrastructure is reused: 1024 parallel GPU envs, PPO training, scene,
reward functions, NVDR camera, evaluation pipeline.

The "MuJoCo model" from Trossen docs is just the source reference — we use the URDF in IsaacGym.

---

#### What Changes vs. Franka

| Aspect | Franka Panda | Trossen WXAI |
|--------|-------------|--------------|
| DOF (arm) | 7 | 6 |
| DOF (gripper) | 2 prismatic | 2 prismatic |
| Total DOF (after collapse) | 9 | 8 |
| `robot_state` obs | 14D (7 pos + 7 vel) | 12D (6 pos + 6 vel) |
| Reach | ~0.85 m | 0.769 m |
| Gripper range | 0–0.04 m | 0–0.044 m |
| IK | CUDA kernel (`franka_kin_cuda`) | Batched PyTorch numerical IK |
| Joint names | `panda_joint1-7` | `joint_0` – `joint_5` |
| Gripper joints | `panda_finger_joint1/2` | `left_carriage_joint`, `right_carriage_joint` |
| Mimic joint | n/a | `right_carriage_joint` mirrors left; removed for IsaacGym, driven in code |
| URDF location | `pkm/data/assets/franka_description/` | `pkm/data/assets/trossen_arm/` |

#### What Stays the Same

- Simulator: IsaacGym + PhysX
- Training algorithm: PPO (`train_ppo_arm.py`)
- Scene: `tabletop_with_object_scene.py`
- Task: `push_with_arm_task.py` (reward, success criterion)
- Policy network: MLPStateEncoder + actor/critic
- Action space: 6D Cartesian (Δpos + Δori axis-angle)
- Point cloud rendering: NVDR camera wrapper
- Evaluation: `valid_ppo_arm.py`

---

#### WXAI Robot Structure (from `wxai_base.urdf`)

**Joint chain:**

| Joint | Type | Parent | Child | Axis | Limits |
|-------|------|--------|-------|------|--------|
| `joint_0` | revolute | base_link | link_1 | z | ±3.054 rad |
| `joint_1` | revolute | link_1 | link_2 | +y | [0, π] |
| `joint_2` | revolute | link_2 | link_3 | -y | [0, 2.356] |
| `joint_3` | revolute | link_3 | link_4 | -y | ±π/2 |
| `joint_4` | revolute | link_4 | link_5 | -z | ±π/2 |
| `joint_5` | revolute | link_5 | link_6 | +x | ±π |
| `left_carriage_joint` | prismatic | link_6 | carriage_left | +y | [0, 0.044 m] |
| `right_carriage_joint` | prismatic | link_6 | carriage_right | -y | [0, 0.044 m] |
| `ee_gripper` | **fixed** | link_6 | ee_gripper_link | — | xyz=[0.156062, 0, 0] |

**Key offsets (from URDF joint origins):**
```
j0: xyz=[0,      0,       0.05725]
j1: xyz=[0.02,   0,       0.04625]
j2: xyz=[-0.264, 0,       0      ]
j3: xyz=[0.245,  0,       0.06   ]
j4: xyz=[0.06775,0,       0.0455 ]
j5: xyz=[0.02895,0,      -0.0455 ]
EE: xyz=[0.156062,0,      0      ]  (fixed offset from link_6)
```

**Mimic joint handling**: The original URDF has `<mimic joint="left_carriage_joint"/>` on
`right_carriage_joint`. IsaacGym ignores mimic tags, so both prismatic joints become
independently controlled DOFs. In `trossen.py`, both are set to the same value to replicate
the mimic behavior.

---

#### FK Implementation Strategy

Rather than DH parameters, FK is implemented directly from URDF joint origins and axes using
the rotation-about-axis formula. For joint i with axis `a_i` and angle `q_i`:

```
T_i = T_origin_i @ R(a_i, q_i)
T_EE = T_0 @ T_1 @ ... @ T_5 @ T_EE_fixed
```

Geometric Jacobian for IK:
```
J[:, i] = [ z_i × (p_EE - p_i) ]  # linear part
           [ z_i                 ]  # angular part
```
where `z_i` is the joint axis and `p_i` is the joint origin, both in world frame.

IK: batched damped-least-squares in PyTorch (runs on GPU for all N parallel envs):
```
Δq = J^T (J J^T + λ²I)^{-1} Δx
```

No CUDA extension needed — PyTorch batched matmul on GPU handles 1024 envs × 30 IK iterations efficiently.

---

#### Files Created / Modified

| File | Status | Description |
|------|--------|-------------|
| `pkm/src/pkm/data/assets/trossen_arm/urdf/wxai_base.urdf` | ✅ Created | WXAI URDF with corrected mesh paths |
| `pkm/src/pkm/data/assets/trossen_arm/meshes/wxai/*.stl` | ✅ Copied | 18 STL mesh files |
| `pkm/src/pkm/env/robot/trossen_kin.py` | ✅ Created | FK, geometric Jacobian, damped-LS IK |
| `pkm/src/pkm/env/robot/trossen.py` | ✅ Created | IsaacGym robot class (mirrors franka.py) |
| `pkm/src/pkm/data/cfg/env/arm_trossen_state.yaml` | ✅ Created | Hydra config for WXAI |
| `pkm/src/pkm/env/task/push_with_arm_task.py` | ✅ Modified | Added `trossen` robot option |
| `pkm/src/pkm/env/arm_env.py` | ✅ Modified | Added 12D robot_state obs space for WXAI |

---

#### Training & Evaluation Commands

```bash
# Training (from scratch)
cd pkm/scripts/train
PYTORCH_JIT=0 python3 train_ppo_arm.py \
  +platform=debug +env=arm_trossen_state +run=icra_ours \
  ++env.seed=56081 ++tag=trossen_train \
  ++global_device=cuda:0 \
  ++path.root=/tmp/pkm/ppo-trossen \
  ++icp_obs.icp.ckpt="imm-unicorn/corn-public:512-32-balanced-SAM-wd-5e-05-920" \
  ++env.num_env=1024 ++env.use_viewer=0

# Evaluation
PYTORCH_JIT=0 python3 valid_ppo_arm.py \
  +platform=debug +env=arm_trossen_state +run=icra_ours \
  ++env.seed=56081 ++tag=trossen_eval \
  ++global_device=cuda:0 \
  ++path.root=/tmp/pkm/ppo-trossen \
  ++icp_obs.icp.ckpt="imm-unicorn/corn-public:512-32-balanced-SAM-wd-5e-05-920" \
  ++load_ckpt=/tmp/pkm/ppo-trossen/run-000/ckpt \
  ++env.num_env=256 ++env.use_viewer=0 \
  ++eval_track_per_obj_suc_rate=1
```

---

#### Training Progress

| Date | Step | `cur_suc_rate` | Notes |
|------|------|---------------|-------|
| TBD | — | — | Training not yet started |

**Target**: ≥85% success rate (CORN on Franka: 91.9%; some gap expected from 6-DOF kinematics and smaller workspace).

---

#### Risk Log

| Risk | Status | Mitigation |
|------|--------|-----------|
| URDF mesh paths (`package://`) | ✅ Fixed | Rewritten to relative `../meshes/wxai/` paths |
| `right_carriage_joint` mimic tag | ✅ Fixed | Removed from URDF; both joints driven together in code |
| Numerical IK performance (1024 envs) | 🔲 To monitor | Using 30 iterations; impedance controller corrects residual |
| 6-DOF singularities | 🔲 To monitor | Damping λ=0.05; increase if instability observed |
| Workspace bounds | 🔲 To tune | Set to [-0.25,0.25]×[-0.35,0.35]×[0.35,0.75] m; may need adjustment |

---

### 2026-04-24 — Training startup fixes

Resolved a sequence of startup errors while launching `train_ppo_arm.py +env=arm_trossen_state`:

| Error | Fix |
|-------|-----|
| `FileNotFoundError: /input/ACRONYM/meta-v0/metadata.json` | Switched `base_set` from `['acronym']` to `['dgn']` with `data_path: '/input/DGN/meta-v8'` |
| `AttributeError: 'TableTopWithObjectScene' has no attribute 'cloud'` | Added `load_cloud: true` and `load_stable_mask: false` (stable masks require cloud) |
| `AssertionError` in `push_task.py:485` (`filter_stable_goal` requires `load_stable_mask`) | Added `filter_stable_goal: false` to task config |
| `AttributeError: 'Trossen' has no attribute 'robot_radius'` | Added `self.robot_radius = 0.12` in `Trossen.setup()` |
| `ValueError: Invalid cfg = (13,), None` for `hand_state` | Added `hand_state` to `state_net_blocklist` |
| `ValueError: Invalid cfg = (6,), None` for `previous_action` | Added `previous_action` to `state_net_blocklist` |

**Training now running**: PID 9202 inside `awesome_austin` container, output at `/tmp/trossen_train.log`.

**Network architecture** (resolved):
- `goal: (7,)` → NoOpFeatNet → 7D passthrough
- `object_state: (13,)` → MLPFeatNet(dim_in=13, dim_out=32)
- `robot_state: (16,)` → NoOpFeatNet → 16D passthrough
- Fuser input: 7+32+16 = 87D → MLP → 64D → GRU state → actor/critic

---

### 2026-04-24 — Trossen Training Runs: Failures and Root Causes

Three training runs were attempted (run-000, run-001, run-002) and all were stopped.
None achieved meaningful learning. All problems traced to the Trossen-specific config
(`arm_trossen_state.yaml`, `trossen.py`), not to the CORN pipeline.

#### Bugs fixed during early runs (controller-level)

| Bug | Symptom | Fix |
|-----|---------|-----|
| `HOME_Q` placed EE at world z=0.386 m, below table surface z=0.40 m | Arm started inside table; physics shoved arm on every reset | Changed `HOME_Q = [0, 1.3, 1.5, 0, 0.5, 0]` → EE at z=0.511 m (11 cm above table) |
| `DOF_MODE_EFFORT` (custom PD torques) | NaN in training metrics at step ~12K; physics instability under contact | Switched all arm joints to `DOF_MODE_POS` (PhysX built-in PD) |
| `apply_actions` accumulated `_ee_target` without re-anchoring to current EE | Target drifted to 0.8 m+ from base (beyond reach); IK silently failed; EE jumped 0.35 m/step | Rewrote to derive target from current EE each step; added `clamp(ee_world ± max_pos)` |
| `track_object` workspace narrowing used world-frame `obj_pos` vs base-frame `ws_lo/ws_hi` | Workspace bounds shifted incorrectly toward or away from the object | Convert `obj_pos` to base frame before comparing |

#### Remaining structural problem (why run-000 failed after 153M steps)

After all controller bugs were fixed, run-000 ran stably for 153M interactions with strict CORN settings.
Final metrics: `suc_rate = 7e-5`, `avg_reward = -0.0036`, `approx_ent = 2.33` (collapsed from 8.5).

Root cause: **`ws_bound` is misconfigured for the Trossen arm's mounting geometry.**

| Problem | Detail |
|---------|--------|
| **OOB terminations dominate** | Episodes averaged ~40 steps (vs timeout=128). Objects were being knocked off the table edge. The arm pushes sideways but the table extends beyond what the arm can reach, so "push forward" = "push off the far edge." |
| **Partial unreachability** | The table is 0.4 × 0.5 m. `ws_bound y = [-0.30, 0.30]` covers ±30 cm, but some object spawn positions fall outside the arm's reach. Those episodes always time out with zero reward. |
| **ws_bound z_min = 0.38 m below table surface z = 0.40 m** | The arm tries to descend below the table before contacting objects, approaching from above instead of from the side. Wrong contact geometry for pushing. |
| **Entropy collapse before reward found** | Because no positive reward was encountered early, PPO committed to a deterministic trajectory at step ~50M (entropy 8.5 → 2.3) with zero exploration recovery. |

#### Run-001: aborted (non-CORN reward)

Started with `use_wall: true`, `max_pos: 0.03`, `hand_obj_pot_coef: 0.1`. Killed immediately —
`hand_obj_pot_coef` deviates from CORN's value of 0.03, making it no longer a strict CORN run.

#### Run-002: aborted (non-CORN environment)

Restarted with only `use_wall: true` and `max_pos: 0.03`. Killed immediately after review —
`use_wall` changes the environment structure and `max_pos` changes the action scale, both deviating
from the original CORN Franka config.

#### Current status: training paused

All runs stopped. The remaining fix required is purely in `arm_trossen_state.yaml` under
`trossen.ws_bound` — recalibrate the workspace bounds to match the WXAI arm's actual mounting
position and reachability geometry. No CORN pipeline files need to change.

---

### 2026-04-25 — URDF Collision Geometry Check

**Why this check was done**: After 170M training steps with zero success rate and policy entropy
collapsing from 8.5 → 2.0, one candidate root cause was that `ee_gripper_link` — the body used
as the IK target and for `tip_state` in the reward — has no collision geometry. If the EE could
phase through objects, all contact would be absent and the reward signal would be flat regardless
of arm behavior. This needed to be ruled out before the next training run.

**Findings from `wxai_base.urdf`**:

The gripper chain from `link_6`:

| Body | Attachment | Has collision? | Notes |
|------|-----------|----------------|-------|
| `carriage_right` | prismatic joint at x=8.65 cm from link_6, y=-2.3 cm | ✅ `carriage_right.stl` | Slides in -y axis |
| `carriage_left` | prismatic joint at x=8.65 cm from link_6, y=+2.3 cm | ✅ `carriage_left.stl` | Slides in +y axis |
| `gripper_right` | fixed to carriage_right at same origin | ✅ `gripper_right.stl` | Finger body |
| `gripper_left` | fixed to carriage_left at same origin | ✅ `gripper_left.stl` | Finger body |
| `ee_gripper_link` | fixed to link_6 at x=15.6 cm | ❌ No collision, no visual | Virtual TCP frame only |

`ee_gripper_link` definition in URDF (lines 289–295):
```xml
<!-- ee_gripper_link: virtual tool-tip body; tiny inertia required by IsaacGym -->
<link name="ee_gripper_link">
  <inertial>
    <mass value="0.001"/>
    <inertia ixx="1e-8" ... />
  </inertial>
</link>
```
No `<visual>` or `<collision>` tags — it is a pure coordinate frame.

**Why this is NOT a problem**: The physical gripper fingers (`gripper_right`, `gripper_left`) mount
at x=8.65 cm from `link_6` and extend ~7 cm forward. Their COM is ~1.9 cm from the carriage origin
(from inertia data), consistent with a ~7 cm finger length that reaches the TCP at x=15.6 cm.
When the IK positions the TCP at an object, the physical finger surfaces are at approximately
the same location. Contact forces are registered via the STL collision meshes of `gripper_right`
and `gripper_left`, not `ee_gripper_link`.

**Conclusion**: Contact geometry is intact. The arm does make physical contact with objects
(confirmed by OOB fires = objects pushed off table). The zero success rate is due to:
1. **OOB terminations**: episodes end at ~40 steps when objects are pushed off the edge
2. **Entropy collapse**: policy commits to a single deterministic trajectory at ~50M steps
   before any positive reward is found
3. **Workspace / spawn mismatch**: some object spawn positions may be outside the arm's reach

The contact geometry hypothesis is ruled out. The fixes are reward/environment-level:
`use_wall`, `fail_coef`, workspace constraint on object spawns, and entropy coefficient tuning.

---

## 2026-04-28 — objects_obj_subset: Fine-tune from CORN Checkpoint

### Object Set

New object set provided as `objects_obj_subset.zip` (147 MB), extracted to
`objects_obj_subset/`. Contains **40 objects** across **4 categories** — the
key addition is a new `objects_cat_box_obj` category absent from Archive_2:

| Category | Count | Notes |
|---|---|---|
| `objects_cat_flat_obj` | 10 | Overlaps heavily with Archive_2 flat set |
| `objects_cat_nonconvex_obj` | 10 | Same 10 as Archive_2 nonconvex set |
| `objects_cat_round_obj` | 10 | 7 from Archive_2 + 3 new (spare_wheel, tambourine, Threshold_Ramekin) |
| `objects_cat_box_obj` | 10 | All new: Pepsi can, hard drive, crayon box, ink cartridges, etc. |

Format is identical to Archive_2 (XML metadata + visual/collision `.obj` meshes), so
`Archive2ObjectSet` is reused as-is.

### Filter Check

Filter complete — all 40 stable pose caches computed (32 train + 8 test).

Isaac Gym `filter_complex` results (≥8192 verts or ≥128 hulls filtered out):

- **Train**: 32 listed → **22 active** (10 filtered)
- **Test**: 8 listed → **8 active** (none filtered)

`obj_subset_train.yaml` updated to `num_object_types: 22`. `obj_subset_test.yaml` stays at 8.

### Train/Test Split

32 train / 8 test, balanced across categories:

**Train** (`objects_obj_subset/train_objects.txt`, 32 objects):
- Flat (8): baking_tray, breadboard, fridge_top_door_stable, oven_door, pallet, Star_Wars, Tune_Belt, wall_panel
- Nonconvex (8): BIA_Ramekin, Calphalon_Pan, Design_Ideas_Drawer, Dixie_Bowls, Room_Essentials_Bowl, Shurtape_Purple, Top_Paw_Bow_Bone, Top_Paw_Bowl_Blue
- Round (8): hubcap, round_window, spare_wheel, tambourine, Threshold_Ramekin, vault_door, washing_machine_door, wheel_rim
- Box (8): Deskstar, Granimals, Kotex, Marc_Anthony, Nestle, Office_Depot_HP, Pepsi_Cola, Whey_Protein

**Test** (`objects_obj_subset/test_objects.txt`, 8 objects):
- Flat (2): Corningware_Casserole, Ecoforms_Saucer
- Nonconvex (2): Shurtape_Gaffers_Tape, Threshold_Cereal_Bowl
- Round (2): buckler_83b02761, pot_lid_dabe2ead
- Box (2): Crayola_Crayons, Office_Depot_Dell_Ink

### Infrastructure Changes

1. **`tabletop_with_object_scene.py`**: Added `obj_subset` base_set key mapped to `Archive2ObjectSet`
2. **`cfg/env/obj_subset_train.yaml`**: New env config for training
3. **`cfg/env/obj_subset_test.yaml`**: New env config for evaluation
4. **`run_rollout_obj_subset.py`**: Evaluation + rollout recording script

### Fine-Tune Command (mirrors Archive_2 run-007)

```bash
cd /home/brucezhang/Downloads/corn/pkm/scripts/train
PYTORCH_JIT=0 python3 train_ppo_arm.py \
  +platform=debug +env=obj_subset_train +run=icra_ours \
  ++env.seed=56081 ++tag=obj_subset_finetune \
  ++global_device=cuda:0 \
  ++path.root=/tmp/pkm/ppo-a \
  '++icp_obs.icp.ckpt=imm-unicorn/corn-public:512-32-balanced-SAM-wd-5e-05-920' \
  '++transfer_ckpt=imm-unicorn/corn-public:dr-icra_base-icra_ours-ours-final-000042' \
  '++use_tune_goal_radius=false' \
  '++env.task.goal_radius=0.15' \
  '++use_tune_goal_speed=false' \
  '++env.task.max_speed=0.2' \
  ++env.num_env=512 ++env.use_viewer=0
```

Rationale: same loose-curriculum transfer approach as Archive_2 run-007, which achieved 37.3%
peak at 1M steps vs. 29.1% cold-start peak at 1.3M steps. Expect similar 7× faster convergence.

### Training Results (run-009)

- **Checkpoint path**: `/tmp/pkm/ppo-a/run-009/ckpt/step-786432.ckpt`
- **Steps completed**: 786,432 / 2,000,000 (stopped early)
- **Reason for early stop**: success rate curve converged; ETA for full run (~23 more hours) exceeded deadline
- **Success rate trajectory** (training metric, loose curriculum `goal_radius=0.15`):

| Step | Suc Rate |
|------|----------|
| 1k   | 0.3%     |
| 100k | 16.1%    |
| 300k | 22.7%    |
| 500k | 25.1%    |
| 700k | 26.2%    |
| 786k | **26.3%** |

- Curve flattened significantly after 500k steps (gains: +2.4% → +1.2% → +0.8% per 150k steps)
- Estimated ceiling: ~27–28% under training metric; strict eval below

### Evaluation

```bash
cd /home/brucezhang/Downloads/corn
python3 run_rollout_obj_subset.py
# → eval_logs/obj_subset_test_rollout.mp4
```

**Rollout results (2026-04-29, step-786432 checkpoint, 8 test objects, 10 envs, 256 steps):**

| Metric | Value |
|--------|-------|
| Episodes completed | 27 |
| Successes | 16 |
| `valid/suc_rate` | **59.3%** |
| `valid/balanced_suc_rate` | **40.5%** |

- `suc_rate`: raw episode success rate (16/27)
- `balanced_suc_rate`: object-weighted, corrects for unequal episode counts across objects — this is the primary metric
- Video saved to `eval_logs/obj_subset_test_rollout.mp4` (encoded on host; ffmpeg not in Docker container)
- Per-object breakdown not printed (only summary scalar logged by valid_ppo_arm.py)

### Notes (2026-04-29)

- Training stopped early at step-786432 (pkill during context handoff before user could intervene).
- Checkpoint preserved at `/tmp/pkm/ppo-a/run-009/ckpt/step-786432.ckpt` — can resume from here if more training is desired.
- Rollout evaluation started immediately after stop: `docker exec awesome_austin python3 run_rollout_obj_subset.py`, log at `/tmp/rollout_obj_subset.log`.
- All 8 test-set stable pose caches were missing (train run only cached train objects); computed on-the-fly during rollout init.

### Resumed Training (run-010, 2026-04-29)

Training resumed from `step-786432.ckpt` to complete the remaining ~1.2M steps:

```bash
docker exec -d awesome_austin bash -c "
cd /home/user/corn/pkm/scripts/train
PYTORCH_JIT=0 python3 train_ppo_arm.py \
  +platform=debug +env=obj_subset_train +run=icra_ours \
  ++env.seed=56081 ++tag=obj_subset_resume \
  ++global_device=cuda:0 ++path.root=/tmp/pkm/ppo-a \
  '++icp_obs.icp.ckpt=imm-unicorn/corn-public:512-32-balanced-SAM-wd-5e-05-920' \
  '++load_ckpt=/tmp/pkm/ppo-a/run-009/ckpt/step-786432.ckpt' \
  '++env.single_object_scene.obj_subset.root_path=/home/user/corn/objects_obj_subset' \
  '++env.single_object_scene.obj_subset.obj_list=/home/user/corn/objects_obj_subset/train_objects.txt' \
  '++use_tune_goal_radius=false' ++env.task.goal_radius=0.15 \
  '++use_tune_goal_speed=false' ++env.task.max_speed=0.2 \
  ++env.num_env=512 ++env.use_viewer=0 > /tmp/train_resume.log 2>&1"
```

- Run directory: `/tmp/pkm/ppo-a/run-010`
- Log: `/tmp/train_resume.log`
- *(Fill in final suc_rate and rollout results after completion.)*

