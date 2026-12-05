# Where Should Invariance Go in IDAAC? Augmentation for Procgen Generalization

CSCE 4604 Advanced Machine Learning, The American University in Cairo.
Authors: Ebram Thabet and Koussay Jaballah.

We test five ways of adding invariance (random crop with consistency losses, pooling, crop plus pooling, feature-level consistency and automatic augmentation selection) to IDAAC and compare them with PPO and IDAAC on unseen Procgen levels. Training uses 200 levels (0-199); validation uses levels 200-249 and test uses levels 250-349.

## Repository layout

```
code/      Patched IDAAC / PPO code (train, models, augmentations, UCB bandit, level evaluation)
results/
  data/      curves.csv (periodic train/test returns), final_eval.csv (final evaluation per run)
  figures/   Result figures
  make_figs.py  Regenerates the figures from the CSV files
```

## Setup

The code is a patched copy of the official [IDAAC repository](https://github.com/rraileanu/idaac) (Raileanu & Fergus, 2021). The files in `code/` replace or extend the matching files of that repository.

1. Clone the official IDAAC repository and create its environment (Python 3.7 and the dependencies listed there: `procgen`, `baselines`, PyTorch).
   ```bash
   git clone https://github.com/rraileanu/idaac.git
   cd idaac
   conda create -n idaac python=3.7 && conda activate idaac
   pip install -r requirements.txt   # procgen, baselines and PyTorch as in the official README
   ```
2. Copy the files from `code/` into the repository, following the official layout:
   - `augment.py`, `bandit.py`, `ppo.py`, `idaac.py`, `daac.py`, `model.py`, `storage.py`, `arguments.py`, `envs.py`, `utils.py`, `distributions.py`, `init.py` go into the `ppo_daac_idaac/` package (`algo` and model files as in the official layout).
   - `train.py`, `eval_levels.py` and `runvar.sh` go in the repository root.
3. `train.py` imports a `hyperparams` module from the official repository, so keep that file.

A GPU is recommended. One 10M-step run took about 10 GPU-hours on an RTX 4080.

## Running experiments

`runvar.sh` trains one run and then evaluates the best and final checkpoints on the fixed level sets:

```bash
# ./runvar.sh <variant_name> <ppo|idaac> <game> <seed> <extra flags>
./runvar.sh idaac idaac starpilot 0                                   # IDAAC baseline
./runvar.sh ppo ppo starpilot 0                                       # PPO baseline
./runvar.sh crop_critic idaac starpilot 0 \
    --use_crop --crop_pad 8 --critic_consistency                      # IDAAC + crop (critic)
./runvar.sh crop_both idaac starpilot 0 \
    --use_crop --crop_pad 8 --actor_consistency --critic_consistency  # IDAAC + crop (both)
./runvar.sh pool idaac starpilot 0 --pooling avg --pool_size 4        # 4x4 pooling
STEPS=25000000 ./runvar.sh idaac idaac coinrun 0                      # longer run
```

Available flags (all off by default, so baselines are unchanged): `--use_crop`, `--crop_pad`, `--actor_consistency`, `--critic_consistency`, `--pooling`, `--pool_size`, `--feat_consistency` and the per-branch augmentation options in `arguments.py`. The `runvar.sh` paths (`~/proj/idaac`, conda environment `idaac`) are specific to our machine and should be edited.

To regenerate the figures from the logged results, run `python results/make_figs.py` from a folder that contains `data/` (the script reads `data/curves.csv` and `data/final_eval.csv`).

## Results summary

Single-seed results are tentative. Only StarPilot was run with three seeds; all other games used one seed. Runs used 10M steps (IDAAC on CoinRun and Maze also has a 25M-step run).

StarPilot test return, three seeds, 10M steps:

| Variant | Mean | Per seed |
|---|---|---|
| IDAAC | 18.1 | 18.5, 20.3, 15.6 |
| IDAAC + crop (actor and critic) | 21.3 | 20.7, 21.9, 21.2 |
| IDAAC + crop (actor only) | 24.1 | 27.6, 24.0, 20.7 |
| IDAAC + crop (critic only) | 23.9 | 31.5, 19.4, 20.7 |
| PPO | 22.2 | 22.5, 19.1, 25.0 |
| PPO + crop | 25.7 | 29.2, 28.3, 19.7 |
| IDAAC + 4x4 pooling (1 seed) | 12.7 | |
| IDAAC + crop + pooling (1 seed) | 20.4 | |

Final test return across games (gap = train minus test return); "Ours" is IDAAC + crop on the critic only:

| Game | PPO test (gap) | IDAAC test (gap) | Ours test (gap) |
|---|---|---|---|
| CoinRun | 8.20 (0.85) | 9.35 (0.55), 25M run | 8.90 (0.35) |
| StarPilot | 22.21 (2.34) | 18.12 (2.07) | 23.89 (0.70) |
| Maze | 4.30 (3.60) | 5.35 (0.70), 25M run | 5.10 (0.30) |
| Jumper | 5.65 (2.35) | 5.85 (2.05) | 5.70 (2.30) |

Extensions on StarPilot (seed 0): the IDAAC baseline scored 18.5, feature-level critic consistency 17.6, and feature-level consistency with UCB augmentation selection and a shared reward 19.2.

### Findings

- Only input-level crop helped, and only on StarPilot (IDAAC from 18.1 to 21.3-24.1). CoinRun, Maze and Jumper showed no clear change.
- Crop placement (actor, critic or both) cannot be separated from seed noise. The first critic-only seed scored 31.5, but the next two scored 19.4 and 20.7.
- Pooling, feature-level consistency and automatic augmentation selection gave no gain over the IDAAC baseline. The shared-reward bandits chose the same augmentation for both branches (cutout on StarPilot, shift on Jumper).
- PPO + crop (25.7) matches IDAAC + crop at 10M steps, and the best augmentation depends on the game.

### Limitations

One seed for everything except StarPilot, and 10M steps instead of 25M. Adaptive crop was stopped before producing results, and a representation-similarity analysis was not run.

## Reference

Raileanu, R., & Fergus, R. (2021). Decoupling value and policy for generalization in reinforcement learning. Proceedings of the 38th International Conference on Machine Learning.

Cobbe, K., Hesse, C., Hilton, J., & Schulman, J. (2020). Leveraging procedural generation to benchmark reinforcement learning. Proceedings of the 37th International Conference on Machine Learning.
