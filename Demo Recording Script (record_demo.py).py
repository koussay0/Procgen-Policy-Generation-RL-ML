"""Record one test-level episode per checkpoint and save an mp4 with a running return counter.

Put this file next to eval_levels.py (inside the idaac/ folder) and run it the same way:
    PYTHONPATH=<folder containing ppo_daac_idaac> python record_demo.py ...

Single agent:
    python record_demo.py --env_name starpilot --algo idaac \
        --ckpt runs/starpilot_s0.pt --label "IDAAC" --level 260 --out demo_idaac.mp4

Side by side (same level, same game):
    python record_demo.py --env_name starpilot --algo idaac \
        --ckpt runs/idaac_starpilot_s0.pt runs/ours_starpilot_s0.pt \
        --label "IDAAC" "IDAAC + crop" --level 260 --out demo_side_by_side.mp4

Requirements: procgen, baselines, torch, imageio, imageio-ffmpeg, pillow, numpy.
"""
import argparse
import numpy as np
import torch
import imageio
from PIL import Image, ImageDraw, ImageFont
from procgen import ProcgenEnv
from baselines.common.vec_env import VecExtractDictObs

MAX_STEPS = 1000  # Procgen easy-mode episode limit


def load_font(size):
    for name in ("DejaVuSans-Bold.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def rollout(ckpt, algo, env_name, level, device, deterministic, seed_offset=0):
    """Play one episode on a single fixed level. Returns (frames, cumulative_returns)."""
    actor_critic, _ = torch.load(ckpt, map_location=device, weights_only=False)
    actor_critic.to(device).eval()

    # num_levels=1 with start_level=level repeats exactly that level.
    venv = ProcgenEnv(num_envs=1, env_name=env_name, num_levels=1, start_level=level,
                      distribution_mode="easy", render_mode="rgb_array", rand_seed=seed_offset)
    venv = VecExtractDictObs(venv, "rgb")

    def to_tensor(o):
        o = o if o.shape[1] == 3 else o.transpose(0, 3, 1, 2)
        return torch.from_numpy(o).float().to(device) / 255.0

    obs = to_tensor(venv.reset())
    frames, returns, total = [], [], 0.0
    for _ in range(MAX_STEPS):
        with torch.no_grad():
            out = actor_critic.act(obs, deterministic=deterministic)
            action = out[1] if algo == "ppo" else out[2]
        action = action.reshape(-1).cpu().numpy()
        obs_np, reward, done, infos = venv.step(action)
        total += float(reward[0])
        if done[0]:
            break  # the frame after "done" belongs to a new episode, so do not record it
        frames.append(infos[0]["rgb"].copy())  # 512x512 render of the current state
        returns.append(total)
        obs = to_tensor(obs_np)
    venv.close()
    return frames, returns, total


def annotate(frame, label, ret, size=512):
    img = Image.fromarray(frame).resize((size, size), Image.NEAREST)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, size, 44], fill=(20, 20, 20))
    d.text((10, 8), label, font=load_font(26), fill=(255, 255, 255))
    txt = f"Return: {ret:.1f}"
    w = d.textlength(txt, font=load_font(26))
    d.text((size - w - 10, 8), txt, font=load_font(26), fill=(120, 255, 140))
    return np.asarray(img)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env_name", required=True)
    p.add_argument("--algo", required=True, choices=["ppo", "idaac"])
    p.add_argument("--ckpt", nargs="+", required=True, help="one or two checkpoints")
    p.add_argument("--label", nargs="+", default=None)
    p.add_argument("--level", type=int, default=260, help="test levels are 250-349")
    p.add_argument("--out", required=True)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--deterministic", action="store_true",
                   help="argmax actions (the evaluation in eval_levels.py samples)")
    p.add_argument("--hold", type=float, default=1.5, help="seconds to hold the last frame")
    a = p.parse_args()

    labels = a.label or [c.split("/")[-1] for c in a.ckpt]
    assert len(labels) == len(a.ckpt)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    runs = []
    for ck, lb in zip(a.ckpt, labels):
        frames, rets, total = rollout(ck, a.algo, a.env_name, a.level, device, a.deterministic)
        print(f"{lb}: {len(frames)} steps, final return {total:.1f}")
        runs.append((frames, rets, total, lb))

    n = max(len(r[0]) for r in runs) + int(a.hold * a.fps)
    writer = imageio.get_writer(a.out, fps=a.fps, codec="libx264", quality=8)
    for t in range(n):
        tiles = []
        for frames, rets, total, lb in runs:
            if t < len(frames):
                tiles.append(annotate(frames[t], lb, rets[t]))
            else:  # finished: hold the last frame with the final return
                tiles.append(annotate(frames[-1], lb, total))
        writer.append_data(np.hstack(tiles))
    writer.close()
    print("saved", a.out)


if __name__ == "__main__":
    main()
