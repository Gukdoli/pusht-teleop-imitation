# M0 (탐색) 결과 기록 — LeRobot + MuJoCo 스택 파악

날짜: 2026-06-16. 목적: 스택이 어떻게 생겼는지 파악. **커스텀 태스크/데이터셋은 만들지 않음.**

## 확정된 환경

| 항목 | 값 |
|---|---|
| OS | Ubuntu 22.04.5 LTS |
| 가상환경 | conda (miniconda3), 전용 env `lerobot`, **Python 3.12.13** (base는 3.10 → 너무 낮음) |
| LeRobot | **0.5.1** (PyPI), `pip install 'lerobot[aloha]'` |
| PyTorch | **2.10.0+cu128**, CUDA build 12.8, cuDNN 9.10.2 |
| GPU | **RTX 4090 Laptop GPU (16GB VRAM)**, sm_8.9, 드라이버 580 / CUDA 13.0 (torch에서 인식 OK) |
| 시뮬레이터 | **MuJoCo 3.8.1** + dm-control 1.0.41, gym-aloha 0.1.4, gymnasium 1.3.0 |
| 비디오 디코딩 | torchcodec 0.10.0 + **ffmpeg 7.1.1** (8.x는 비호환 — 아래 함정 참조) |
| 헤드리스 렌더 | `MUJOCO_GL=egl` |

## 설치 명령 (실제로 사용한 것)

```bash
# 1. 격리 env (Python 3.12 필수: LeRobot 0.5.1은 >=3.12, torch>=2.10)
conda create -y -n lerobot python=3.12
conda activate lerobot

# 2. ffmpeg는 7.1.1로 고정 (torchcodec 0.10이 ffmpeg 8 비호환)
conda install -y ffmpeg=7.1.1 -c conda-forge

# 3. LeRobot + MuJoCo(aloha) extra
pip install 'lerobot[aloha]'

# 4. torchcodec가 conda libstdc++(CXXABI_1.3.15)를 쓰도록 env에 고정
conda env config vars set LD_LIBRARY_PATH=$CONDA_PREFIX/lib
conda deactivate && conda activate lerobot   # 재활성화로 적용
```

## 함정 (M0에서 실제로 겪음)

1. **`policy.repo_id` 누락 에러**: `lerobot-train`은 `push_to_hub`가 기본 true라 hub repo_id를 요구.
   허브 업로드 안 할 땐 `--policy.push_to_hub=false` 필요.
2. **torchcodec 로드 실패 (ffmpeg 8)**: `conda install ffmpeg`는 8.0.1을 깔지만 torchcodec 0.10은
   libavutil 57~59(ffmpeg ≤7)만 지원 → `ffmpeg=7.1.1`로 다운그레이드.
3. **torchcodec 로드 실패 (CXXABI_1.3.15)**: ffmpeg 7로 내려도 conda ffmpeg가 openvino를 끌어오고,
   시스템 `/lib/x86_64-linux-gnu/libstdc++.so.6`엔 CXXABI_1.3.15가 없음. conda env의 libstdc++엔 있음
   → `LD_LIBRARY_PATH=$CONDA_PREFIX/lib`로 해결 (env 변수로 영구 고정).
4. **`lerobot-eval` 정책 로드**: `--policy.pretrained_path`만으론 부족, `--policy.type=act`도 같이 줘야
   draccus가 PreTrainedConfig를 디코드함.

## CLI 사용법 (확인됨)

전체 스크립트: `lerobot-train, lerobot-eval, lerobot-info, lerobot-record, lerobot-replay,
lerobot-dataset-viz, lerobot-edit-dataset, lerobot-calibrate, lerobot-teleoperate` 등.
정책 타입: act, diffusion, pi0, pi05, smolvla, vqbet, tdmpc 등.
시뮬 env.type: **aloha, pusht, gym_manipulator, libero, metaworld**, isaaclab_arena.

### 학습 (소규모 스모크, 실제 실행)
```bash
lerobot-train \
  --dataset.repo_id=lerobot/aloha_sim_transfer_cube_human \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --output_dir=/tmp/lerobot_m0/act_smoke --job_name=m0_act_smoke \
  --batch_size=4 --steps=20 --log_freq=5 \
  --save_checkpoint=true --save_freq=20 --eval_freq=0 \
  --num_workers=2 --wandb.enable=false
```
- 결과: 20스텝 정상, loss 57.1 → 16.4, 체크포인트 저장 확인.
- 체크포인트 구조: `outputs/.../checkpoints/<step>/pretrained_model/`
  (config.json, model.safetensors(~207MB), policy_pre/postprocessor*, train_config.json)
  + `training_state/`(optimizer, rng, step). `checkpoints/last`는 최신으로의 심볼릭.

### 평가 (헤드리스, 실제 실행)
```bash
MUJOCO_GL=egl lerobot-eval \
  --policy.type=act \
  --policy.pretrained_path=/tmp/lerobot_m0/act_smoke/checkpoints/last/pretrained_model \
  --policy.device=cuda \
  --env.type=aloha --env.task=AlohaTransferCube-v0 \
  --eval.n_episodes=2 --eval.batch_size=2 \
  --output_dir=/tmp/lerobot_m0/eval_smoke
```
- 결과: 2 에피소드 헤드리스 롤아웃 정상. `pc_success=0.0` (20스텝만 학습했으니 당연), eval_s≈6.6s.
  산출물: `eval_smoke/eval_info.json`(메트릭) + `eval_smoke/videos/aloha_0/eval_episode_*.mp4`.
- 메트릭 키: `avg_sum_reward, avg_max_reward, pc_success(성공률%), n_episodes`. M4 성공률은 여기서 봄.

## 데이터셋 / 포맷

- 포맷: **LeRobotDataset** (HF Hub `repo_id`로 다운로드, 비디오는 mp4 + parquet, torchcodec로 디코드).
- M0 사용 공개 데이터셋: `lerobot/aloha_sim_transfer_cube_human` (MuJoCo aloha sim, 50 에피소드).
- 기본 캐시 위치: `~/.cache/huggingface/lerobot/` (HF_LEROBOT_HOME으로 변경 가능).

## 비고

- M0 산출물은 모두 `/tmp/lerobot_m0/`에 둠 (커스텀 자산 아님, 스모크 테스트용).
- 다음(M1): 태스크 확정 + 시뮬 환경 고정. 후보 env: aloha(transfer/insertion), pusht, metaworld, libero.

## A안 텔레옵 검증 (2026-06-16)

태스크 방향을 **A안 = PushT 환경 + 마우스 텔레옵으로 직접 시연 수집**으로 확정하고,
"PushT를 텔레옵으로 수집 가능한가"를 코드 작성 전 탐색으로 검증함. **결론: 현실적, A안 확정.**
(실제 마우스 조작은 NoMachine 화면에서 사용자가 직접 확인 — 창 정상, 조작 가능, 시연 반복 수집 가능 판단.)

### M2 기록 루프 설계에 쓸 확정 사실

- **`lerobot-record`는 PushT(gym sim)를 못 돌린다.** 0.5.1의 `RecordConfig`는 `robot: RobotConfig`(하드웨어
  로봇)를 필수로 받고 루프가 `robot.get_observation()/send_action()` 기반. `env: EnvConfig` 필드 없음
  ([lerobot/scripts/lerobot_record.py:213]). robots 디렉터리에 sim/gym/pusht 래퍼 없음.
  → **M2는 `LeRobotDataset.create` + 매 스텝 `add_frame`으로 직접 기록하는 커스텀 루프 필요.**
- **gym-pusht 0.1.6 내장 `env.teleop_agent()`는 `self.screen` 미정의 버그**로 그대로 못 씀(원조
  diffusion_policy 코드 잔재). → 기록 루프에서 **마우스를 직접 읽는다**(`pygame.mouse.get_pos()`).
- **좌표 변환: 액션 = 마우스 화면좌표 `(mx, my)` 그대로 사용, y 뒤집기 없음.**
  (원조 `from_pygame`의 `512-my` 뒤집기를 적용했더니 상하 반전됨 → 경험적으로 뒤집기 제거 확정.)
- **제어율 10Hz, 에피소드 300스텝(~30초).** 루프를 10Hz로 묶어야 사람이 맞출 시간이 생기고
  실제 수집 제어율과 일치. (캡 없으면 ~100FPS로 돌아 에피소드가 ~3초에 끝나 조작 불가.)
- **액션 `Box(0, 512, (2,), float32)`** = 밀대(agent)의 목표 위치(PD 제어로 추종, 순간이동 아님).
  **관측 `pixels_agent_pos`** = `{pixels: 96×96 RGB uint8, agent_pos: (2,)}`. fps=10, episode_length=300.
  (정정: 초안의 "384×384"는 오기. 실제 `observation_width/height=96`, 시각화 창만 680×680 — M2에서 확인.)
- **성공 = 커버리지 기반(T블록이 목표 영역 ~95% 덮음), 기준 타이트.** 눈으로 "맞췄다" 싶어도 환경
  기준은 더 빡빡함. → **수집 시 타이트하게 정렬한 시연을 모으고, M4 평가 성공률도 이 기준 위에서 해석.**
- **설치 완료** (`pip install 'lerobot[pusht]'`): `gym-pusht 0.1.6` + `pymunk 6.11.1` (+ pygame 2.6.1).
  env.type=`pusht`, gym id=`gym_pusht/PushT-v0` (factory가 `gym_pusht` 동적 import 후 `gym.make`).

### 수집 전략 (하이브리드 확정)

- **A. 마우스 텔레옵 (메인)** — gym_pusht 위 커스텀 기록 루프. 화면+마우스 필요(Claude 직접 검증 불가).
- **B. 스크립트 정책 (헤드리스 안전망)** — 2D 목표위치 생성기로 대량·재현 가능 시연. A가 막히면 전환.
- **C. 공개 `lerobot/pusht` (베이스라인)** — 원조 휴먼 시연으로 ACT 파이프라인 sanity-check / 부트스트랩.

- 텔레옵 조작감 확인용 일회성 스크립트: `/tmp/pusht_teleop_check.py` (수집/기록 없음, 검증 끝나면 폐기 가능).
</content>
</invoke>
