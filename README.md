WHERE SHOULD INVARIANCE GO IN IDAAC? AUGMENTATION FOR PROCGEN GENERALIZATION
CSCE 4604 Advanced Machine Learning, The American University in Cairo
Authors: Ebram Thabet (900214496) and Koussay Jaballah (900234021)

We test five ways of adding invariance to IDAAC (random crop with consistency
losses, pooling, crop plus pooling, feature-level consistency, and automatic
augmentation selection with UCB) and compare them with PPO and IDAAC on unseen
Procgen levels. Training uses levels 0-199, validation uses levels 200-249,
test uses levels 250-349.

Items marked TODO must be filled in by the authors before submission.


======================================================================
1. WHAT IS SUBMITTED
======================================================================

Requirement                         Where it is
----------------------------------  ------------------------------------------
1. Full working code, as notebook   Procgen_Generalization.ipynb (runs the
                                    whole pipeline) and code/ (our patched
                                    IDAAC / PPO source files)
2. Dependencies + installation      Section 3 of this file
3. Data files                       Section 4: no dataset to download. The
                                    logged results are in results/data/
4. Model weights                    Section 5: TODO_WEIGHTS_LINK

Folder layout:

  Readme.txt
  Procgen_Generalization.ipynb   End-to-end notebook (setup, train, evaluate, plot)
  code/                          Patched IDAAC / PPO code (train, models,
                                 augmentations, UCB bandit, level evaluation)
  results/
    data/                        curves.csv (periodic train/test returns),
                                 final_eval.csv (final evaluation per run)
    figures/                     Result figures
    make_figs.py                 Regenerates the figures from the CSV files
  weights/                       Model checkpoints (or a link, see section 5)


======================================================================
2. QUICK START (NOTEBOOK)
======================================================================

1. Do the installation in section 3 (conda environment "idaac").
2. From inside that environment, start Jupyter in the submission folder:
       jupyter notebook Procgen_Generalization.ipynb
3. Run the cells in order. The notebook:
   - checks the environment,
   - clones the official IDAAC repository and copies our code/ files into it,
   - trains one run (default: a 200,000-step quick check; set STEPS = 10000000
     for a real 10M-step run),
   - evaluates it on the unseen levels,
   - evaluates saved weights without training,
   - regenerates the figures from the logged results.
4. To only look at the results, skip training: run the cells in sections 1, 2
   and 7 of the notebook (figures from results/data/).


======================================================================
3. DEPENDENCIES AND INSTALLATION
======================================================================

Our code is a patched copy of the official IDAAC repository
(Raileanu and Fergus, 2021): https://github.com/rraileanu/idaac
The files in code/ replace or extend the matching files of that repository.

3.1 Dependencies

  Python        3.7 (the version the official IDAAC repository requires)
                TODO: confirm. Some of our logs were produced with a newer
                Python (3.12). State here the exact version you used.
  procgen       as in the official IDAAC requirements
  baselines     OpenAI baselines, as in the official IDAAC requirements
  PyTorch       as in the official IDAAC requirements
  numpy         TODO version
  pandas        TODO version (used by results/make_figs.py)
  matplotlib    TODO version (used by results/make_figs.py)
  jupyter       needed to run the notebook
  GPU           recommended. One 10M-step run took about 10 GPU-hours on an
                NVIDIA RTX 4080.

  TODO: run "pip freeze > requirements.txt" (and "conda env export >
  environment.yml") inside your working "idaac" environment and submit both
  files, so the exact versions are recorded.

3.2 Install

  git clone TODO_YOUR_REPO_URL
  cd TODO_YOUR_REPO_NAME

  # official IDAAC repository + its environment
  git clone https://github.com/rraileanu/idaac.git
  cd idaac
  conda create -n idaac python=3.7
  conda activate idaac
  pip install -r requirements.txt     # procgen, baselines and PyTorch
  pip install jupyter pandas matplotlib

3.3 Copy our code into the official repository (the notebook does this for you)

  - augment.py, bandit.py, ppo.py, idaac.py, daac.py, model.py, storage.py,
    arguments.py, envs.py, utils.py, distributions.py, init.py
        go into the ppo_daac_idaac/ package (ppo.py, idaac.py and daac.py go in
        its algo/ folder, as in the official layout)
  - train.py, eval_levels.py and runvar.sh
        go in the repository root
  - train.py imports a "hyperparams" module from the official repository, so
    keep that file.

3.4 Check the install

  python -c "import procgen, torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"


======================================================================
4. DATA
======================================================================

There is NO dataset to download or upload. Procgen generates its game levels
procedurally from a level number, so the data is produced by the code at run
time. The level sets are fixed by number, so anyone can reproduce them:

  Training levels      0 to 199
  Validation levels    200 to 249  (used to pick the best checkpoint, not to
                                    report results)
  Test levels          250 to 349  (100 unseen levels)

Games: CoinRun, StarPilot, Maze, Jumper. Input: 64x64 RGB frame. Output: 1 of
15 discrete actions.

Logged results (small CSV files, included in the submission):
  results/data/curves.csv        periodic train/test returns during training
  results/data/final_eval.csv    final evaluation per run


======================================================================
5. MODEL WEIGHTS
======================================================================

Checkpoints are saved by runvar.sh as:

  models/<run>/agent-<game>-<algo>-s<seed>-best.pt    best on validation levels
  models/<run>/agent-<game>-<algo>-s<seed>.pt         last checkpoint

TODO: choose one and delete the other line.
  - If the weights are under 1 GB in total, upload them in the submission form
    and put them in weights/.
  - Otherwise, host them at a permanent link (Google Drive, Hugging Face or
    Zenodo; set to "anyone with the link can view" and test in a private
    window) and write it here:
        Weights: TODO_WEIGHTS_LINK

Evaluate a checkpoint on the unseen test levels (no training), from the
official repository root:

  python eval_levels.py --env_name starpilot --algo idaac \
      --model_path weights/agent-starpilot-idaac-s0-best.pt \
      --out result.json --tag best

The notebook does the same in section 6.


======================================================================
6. RUNNING EXPERIMENTS FROM THE COMMAND LINE
======================================================================

runvar.sh trains one run and then evaluates the best and the final checkpoint
on the fixed level sets:

  # ./runvar.sh <variant_name> <ppo|idaac> <game> <seed> <extra flags>

  ./runvar.sh idaac idaac starpilot 0                      # IDAAC baseline
  ./runvar.sh ppo ppo starpilot 0                          # PPO baseline
  ./runvar.sh crop_critic idaac starpilot 0 \
      --use_crop --crop_pad 8 --critic_consistency         # IDAAC + crop (critic)
  ./runvar.sh crop_both idaac starpilot 0 \
      --use_crop --crop_pad 8 --actor_consistency --critic_consistency   # crop (both)
  ./runvar.sh pool idaac starpilot 0 --pooling avg --pool_size 4         # 4x4 pooling
  STEPS=25000000 ./runvar.sh idaac idaac coinrun 0         # longer run

Available flags (all off by default, so the baselines are unchanged):
  --use_crop  --crop_pad  --actor_consistency  --critic_consistency
  --pooling  --pool_size  --feat_consistency
  and the per-branch augmentation options in arguments.py.

IMPORTANT: the paths inside runvar.sh (~/proj/idaac and the conda environment
named "idaac") are specific to our machine. Edit them to match your setup
before running.

Regenerate the figures from the logged results:

  cd results
  python make_figs.py        # reads data/curves.csv and data/final_eval.csv


======================================================================
7. RESULTS SUMMARY
======================================================================

Single-seed results are tentative. Only StarPilot was run with three seeds;
all other games used one seed. Runs used 10M steps (IDAAC on CoinRun and Maze
also has a 25M-step run).

StarPilot test return, three seeds, 10M steps:

  Variant                              Mean   Per seed
  IDAAC                                18.1   18.5, 20.3, 15.6
  IDAAC + crop (actor and critic)      21.3   20.7, 21.9, 21.2
  IDAAC + crop (actor only)            24.1   27.6, 24.0, 20.7
  IDAAC + crop (critic only)           23.9   31.5, 19.4, 20.7
  PPO                                  22.2   22.5, 19.1, 25.0
  PPO + crop                           25.7   29.2, 28.3, 19.7
  IDAAC + 4x4 pooling (1 seed)         12.7
  IDAAC + crop + pooling (1 seed)      20.4

Final test return across games (gap = train minus test return).
"Ours" is IDAAC + crop on the critic only:

  Game        PPO test (gap)   IDAAC test (gap)          Ours test (gap)
  CoinRun     8.20 (0.85)      9.35 (0.55), 25M run      8.90 (0.35)
  StarPilot   22.21 (2.34)     18.12 (2.07)              23.89 (0.70)
  Maze        4.30 (3.60)      5.35 (0.70), 25M run      5.10 (0.30)
  Jumper      5.65 (2.35)      5.85 (2.05)               5.70 (2.30)

Extensions on StarPilot (seed 0): the IDAAC baseline scored 18.5, feature-level
critic consistency 17.6, and feature-level consistency with UCB augmentation
selection and a shared reward 19.2.

Findings
  - Only input-level crop helped, and only on StarPilot (IDAAC from 18.1 to
    21.3-24.1). CoinRun, Maze and Jumper showed no clear change.
  - Crop placement (actor, critic or both) cannot be separated from seed noise.
    The first critic-only seed scored 31.5, but the next two scored 19.4 and
    20.7.
  - Pooling, feature-level consistency and automatic augmentation selection
    gave no gain over the IDAAC baseline. The shared-reward bandits chose the
    same augmentation for both branches (cutout on StarPilot, shift on Jumper).
  - PPO + crop (25.7) matches IDAAC + crop at 10M steps, and the best
    augmentation depends on the game.

Limitations
  One seed for everything except StarPilot, and 10M steps instead of 25M.
  Adaptive crop was stopped before producing results, and a
  representation-similarity analysis was not run.


======================================================================
8. REFERENCES
======================================================================

Raileanu, R., and Fergus, R. (2021). Decoupling value and policy for
generalization in reinforcement learning. ICML (PMLR 139).
https://arxiv.org/abs/2102.10330

Cobbe, K., Hesse, C., Hilton, J., and Schulman, J. (2020). Leveraging
procedural generation to benchmark reinforcement learning. ICML (PMLR 119).
https://arxiv.org/abs/1912.01588
