# under construction...

## MuJoCo Warp environment (`.venv-mjw`)

The MimicGen Tracking track (`rl_lab.mimic`) runs in MuJoCo Warp, which needs Python >= 3.11 and Warp's CUDA 12 build (driver 560 is too old for the default CUDA 13 build). It lives in its own venv, next to the Genesis `.venv` (Python 3.10). `rl_lab.mimic` never imports Genesis, and the Genesis envs never import MuJoCo Warp; `rl_lab.geometry`, `rl_lab.superquadrics` and `rl_lab.rl` import in both.

```bash
python3.11 -m venv .venv-mjw
.venv-mjw/bin/python -m pip install -r requirements-mjw.txt
.venv-mjw/bin/python -m pip install --no-deps -e .   # this rl_lab checkout
```

`--no-deps` is safe: rl_lab's dependencies (numpy, torch, gymnasium) are already pinned in `requirements-mjw.txt`, and it keeps pip from replacing the cu124 torch.

Data (not in git):

- MimicGen Stack source demos (11.8 MB) from the Hugging Face dataset `amandlek/mimicgen_datasets`:

```bash
mkdir -p ~/data/mimicgen/source
curl -L -o ~/data/mimicgen/source/stack.hdf5 \
  https://huggingface.co/datasets/amandlek/mimicgen_datasets/resolve/main/source/stack.hdf5
```

- robosuite 1.4.1 assets, which the demo XMLs reference by absolute path:

```bash
.venv-mjw/bin/python -m pip download robosuite==1.4.1 --no-deps -d /tmp/rs
.venv-mjw/bin/python -c "import zipfile; z = zipfile.ZipFile('/tmp/rs/robosuite-1.4.1-py3-none-any.whl'); \
z.extractall('$HOME/data/robosuite-1.4.1', [n for n in z.namelist() if n.startswith('robosuite/models/assets/')])"
```

Tests: `.venv-mjw/bin/python -m pytest -p no:cacheprovider tests` (the mimic tests skip in the Genesis venv). The first MuJoCo Warp kernel compile takes a few minutes; kernels are cached in `~/.cache/warp`.

### Nominal joint-PD tracking error (Stack, M0)

`scripts/replay_stack_tracking.py` replays each demo's Robot reference from its first state with joint PD (`rl_lab.mimic.scene`: kp = armature * w^2, kv = 2 * armature * w, w = 2 pi * 4 Hz, gravity compensation, robosuite torque limits; step t targets frame t + 1 at 20 Hz) and writes per-demo and aggregate errors (arm position and velocity per joint, gripper opening) to `rl_lab/mimic/data/nominal_tracking_stack.json`, the source of this table. Arm error in degrees over the 10 Stack source demos, joints 1-7:

| | j1 | j2 | j3 | j4 | j5 | j6 | j7 |
|---|---|---|---|---|---|---|---|
| max | 0.92 | 3.05 | 0.62 | 3.39 | 1.23 | 2.92 | 3.78 |
| mean | 0.18 | 0.74 | 0.14 | 0.67 | 0.23 | 0.62 | 0.61 |
| velocity max (deg/s) | 3.9 | 16.2 | 12.5 | 14.1 | 16.0 | 15.2 | 19.8 |
| velocity mean (deg/s) | 0.64 | 2.70 | 0.78 | 2.39 | 1.05 | 2.46 | 1.90 |

demo_0 alone: max 2.92, mean <= 0.86 per joint. The error is almost entirely velocity lag (~55 ms). Gripper opening error: mean 1.80 mm, max 11.5 mm (per demo mean 1.4-2.1 mm, max 5.9-11.5 mm, while closing).

Design choices, not robosuite behaviour: gravity compensation on the robot and gripper bodies, and the equality constraint that mirrors finger 2 on finger 1 (one gripper command). "Low-gain" PD is relative: kp = armature * w^2 hits the robosuite torque limits at 1.3-1.5 deg error on j1, j6 and j7 (2.9-7.3 deg on j2-j5), so the gains are left as is.
