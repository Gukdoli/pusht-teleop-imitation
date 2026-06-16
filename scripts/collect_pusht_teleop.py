#!/usr/bin/env python3
"""Mouse-teleop collection loop for PushT → LeRobotDataset (project source A).

SPEC §3. Records human demonstrations on ``gym_pusht/PushT-v0`` by reading the
mouse directly and writing episodes with ``LeRobotDataset.create`` + ``add_frame``
(``lerobot-record`` can't drive a gym sim — it requires a hardware ``robot``; M0/§3).

Design (all confirmed against LeRobot 0.5.1 / gym-pusht 0.1.6 — see SPEC §3):
- Feature schema matches the public ``lerobot/pusht`` exactly so source A is
  directly comparable to source C (§4). Image is 96×96 video; state/action are
  float32 (2,); next.reward/done/success included.
- The env runs in ``rgb_array`` mode (so ``obs["pixels"]`` is a real 96×96 array —
  ``render_mode="human"`` makes the pixel observation None). We drive our **own**
  512×512 pygame window from ``env.render()`` (visualization_width/height=512), so
  mouse coords map 1:1 to the action space Box(0,512); **no y-flip, no scaling** (§3.3).
- 10 Hz cap so a human can actually steer (§3.4).
- Frames are buffered in a plain Python list and only committed via add_frame on
  *keep* → discarding is free (writer never touched). save_episode() per kept
  episode; finalize() once at the end (mandatory — else parquet footer is missing
  and the dataset is invalid).
- keep_reason is stored in a sidecar ``keep_reasons.json`` in the dataset root —
  NOT in the dataset schema (would diverge from source C). M4 filters on it (§3.6).

Keys:
    (during episode)  Space = end episode now → go to judgment (for near_success;
                      a real success ends the episode automatically at >95% coverage)
    (post-episode)    S = keep as 'success'   N = keep as 'near_success'   D = discard
                      Q / Esc = finish & finalize

Run inside conda env ``lerobot`` (LD_LIBRARY_PATH is set there). Needs a display.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import time
from pathlib import Path

import gymnasium as gym
import gym_pusht  # noqa: F401  (registers gym_pusht/PushT-v0)
import numpy as np
import pygame

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import HF_LEROBOT_HOME

# ── Fixed task/env facts (SPEC §2, §3.2) ──────────────────────────────────────
TASK = "Push the T block to the target"
FPS = 10
MAX_STEPS = 300  # ~30 s episode (§2)
STEP_DT = 1.0 / FPS  # 10 Hz cap (§3.4)
WINDOW_SIZE = 512  # our display window == action-space extent → mouse maps 1:1 (§3.3)

# Feature schema — identical to public lerobot/pusht (verified M2, 2026-06-16).
# create() auto-adds episode_index/frame_index/timestamp/index/task_index.
FEATURES = {
    "observation.image": {"dtype": "video", "shape": (96, 96, 3),
                          "names": ["height", "width", "channel"]},
    "observation.state": {"dtype": "float32", "shape": (2,),
                          "names": {"motors": ["motor_0", "motor_1"]}},
    "action": {"dtype": "float32", "shape": (2,),
               "names": {"motors": ["motor_0", "motor_1"]}},
    "next.reward": {"dtype": "float32", "shape": (1,), "names": None},
    "next.done": {"dtype": "bool", "shape": (1,), "names": None},
    "next.success": {"dtype": "bool", "shape": (1,), "names": None},
}

KEEP_SUCCESS = "success"
KEEP_NEAR = "near_success"


def build_frame(obs: dict, action: np.ndarray, reward: float, done: bool,
                success: bool) -> dict:
    """One frame: observation is *before* the action; next.* are the results after.

    Matches FEATURES dtypes/shapes (agent_pos/reward come back float64 → cast).
    The 'task' key is attached later, at add_frame time.
    """
    return {
        "observation.image": np.asarray(obs["pixels"], dtype=np.uint8),
        "observation.state": np.asarray(obs["agent_pos"], dtype=np.float32),
        "action": np.asarray(action, dtype=np.float32),
        "next.reward": np.array([reward], dtype=np.float32),
        "next.done": np.array([done], dtype=bool),
        "next.success": np.array([success], dtype=bool),
    }


def show(window, env) -> None:
    """Render the env at 512×512 and blit it to our window."""
    img = env.render()  # (512, 512, 3) uint8
    surf = pygame.surfarray.make_surface(img.transpose(1, 0, 2))  # (W,H,3) for pygame
    window.blit(surf, (0, 0))
    pygame.display.flip()


def wait_for_judgment(window, env) -> str:
    """Block until the operator presses a judgment key. Returns one of:
    'success' | 'near_success' | 'discard' | 'quit'. Keeps the window responsive.
    """
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return "quit"
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_s:
                    return KEEP_SUCCESS
                if event.key == pygame.K_n:
                    return KEEP_NEAR
                if event.key == pygame.K_d:
                    return "discard"
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    return "quit"
        time.sleep(0.02)


def record_episode(env, window, max_steps: int):
    """Run one human-teleop episode. Returns (frame_buffer, env_success, max_coverage)."""
    obs, _ = env.reset()
    frame_buf: list[dict] = []
    env_success = False
    max_cov = 0.0
    for _ in range(max_steps):
        t0 = time.perf_counter()
        show(window, env)  # draw current state so the operator can aim
        pygame.event.pump()  # refresh internal input state for get_pos()
        mx, my = pygame.mouse.get_pos()
        # Human window is 512×512 → coords map 1:1 to action space; no y-flip (§3.3).
        action = np.clip([mx, my], 0.0, 512.0).astype(np.float32)

        cur_obs = obs  # observation that precedes this action
        obs, reward, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated)
        success = bool(info.get("is_success", False))
        env_success = env_success or success
        max_cov = max(max_cov, float(info.get("coverage", 0.0)))
        frame_buf.append(build_frame(cur_obs, action, reward, done, success))

        # mid-episode controls: Q/Esc = quit program, Space = end this episode now
        end_now = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key in (pygame.K_q, pygame.K_ESCAPE)
            ):
                return frame_buf, env_success, max_cov, True
            if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                end_now = True

        if done or end_now:
            break
        time.sleep(max(0.0, STEP_DT - (time.perf_counter() - t0)))  # 10 Hz cap
    return frame_buf, env_success, max_cov, False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    default_repo = f"local/pusht_teleop_{dt.date.today():%Y%m%d}"
    ap.add_argument("--repo-id", default=default_repo,
                    help=f"LeRobotDataset repo_id (default: {default_repo})")
    ap.add_argument("--root", default=None,
                    help="dataset root dir (default: $HF_LEROBOT_HOME/<repo_id>)")
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    ap.add_argument("--resume", action="store_true",
                    help="resume into an existing dataset instead of creating")
    args = ap.parse_args()

    # resume() refuses root=None (would write into the Hub snapshot cache), so
    # resolve the default root explicitly for both paths.
    root = Path(args.root) if args.root else HF_LEROBOT_HOME / args.repo_id
    if args.resume:
        dataset = LeRobotDataset.resume(args.repo_id, root=root)
    else:
        # create() requires a non-existent root. A prior run can leave an empty
        # 0-episode dataset (create writes meta/info.json before any recording).
        # Self-heal that case; refuse only if real episodes exist.
        if root.exists():
            info = root / "meta" / "info.json"
            n_ep = json.loads(info.read_text()).get("total_episodes", -1) if info.exists() else -1
            if n_ep == 0:
                print(f"[collect] removing empty leftover dataset at {root}")
                shutil.rmtree(root)
            else:
                raise SystemExit(
                    f"Dataset root already exists with {n_ep} episode(s): {root}\n"
                    f"Use --resume to append, or pass a new --repo-id."
                )
        dataset = LeRobotDataset.create(
            repo_id=args.repo_id, fps=FPS, features=FEATURES, root=root,
            robot_type="pusht_teleop", use_videos=True,
        )

    keep_path = Path(dataset.root) / "keep_reasons.json"
    keep_log: dict[str, dict] = {}
    if keep_path.exists():
        keep_log = json.loads(keep_path.read_text())

    # rgb_array so obs["pixels"] is a real 96×96 array; render() gives a 512×512
    # frame we display ourselves (human mode would make obs pixels None).
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos",
                   render_mode="rgb_array",
                   visualization_width=WINDOW_SIZE, visualization_height=WINDOW_SIZE)
    pygame.init()
    window = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
    pygame.display.set_caption("PushT teleop — mouse=steer, Space=end episode | S/N/D judge, Q=finish")

    n_keep = sum(1 for v in keep_log.values())
    n_discard = 0
    print(f"[collect] repo_id={args.repo_id} root={dataset.root}")
    print("[collect] in-episode: Space=end now | judge: S=success N=near_success D=discard | Q=finish")

    try:
        quit_now = False
        while not quit_now:
            frame_buf, env_success, max_cov, quit_now = record_episode(env, window, args.max_steps)
            if quit_now and not frame_buf:
                break
            print(f"[episode] steps={len(frame_buf)} env_success={env_success} "
                  f"max_coverage={max_cov:.3f} → judge (S/N/D, Q=finish)")
            verdict = wait_for_judgment(window, env)
            if verdict == "quit":
                break
            if verdict == "discard":
                n_discard += 1
                print("  discarded.")
                continue

            # Label must reflect the objective env signal: pressing S on an
            # episode the env did NOT confirm (<95% coverage) is auto-downgraded
            # to near_success, so the reason field never disagrees with env_success.
            reason = verdict
            if reason == KEEP_SUCCESS and not env_success:
                reason = KEEP_NEAR
                print(f"  note: env_success=False (cov {max_cov:.3f}) → relabeled "
                      f"S→near_success")

            # keep: commit buffered frames, then save the episode
            for frame in frame_buf:
                dataset.add_frame({**frame, "task": TASK})
            dataset.save_episode()
            ep_idx = dataset.meta.total_episodes - 1  # index just assigned
            keep_log[str(ep_idx)] = {
                "reason": reason,
                "note": f"env_success={env_success}, max_coverage={max_cov:.4f}",
                "env_success": env_success,
                "max_coverage": round(max_cov, 4),
                "ts": dt.datetime.now().isoformat(timespec="seconds"),
            }
            keep_path.write_text(json.dumps(keep_log, indent=2))  # persist each keep
            n_keep += 1
            print(f"  kept as '{reason}' → episode {ep_idx} (total kept={n_keep})")
    finally:
        dataset.finalize()  # mandatory — writes parquet footer (SPEC §3.1)
        env.close()

    n_success = sum(1 for v in keep_log.values() if v["reason"] == KEEP_SUCCESS)
    n_near = sum(1 for v in keep_log.values() if v["reason"] == KEEP_NEAR)
    print("\n[summary] " + json.dumps({
        "repo_id": args.repo_id, "root": str(dataset.root),
        "kept": len(keep_log), "discarded_this_session": n_discard,
        "success": n_success, "near_success": n_near,
        "keep_reasons_json": str(keep_path),
    }, indent=2))


if __name__ == "__main__":
    main()
