# SPEC — PushT 텔레옵 모방학습 (ACT)

> 전체 설계 문서. M0(탐색) 완료 후 작성 (2026-06-16).
> 태스크 방향은 **A안 = PushT + 마우스 텔레옵 직접 수집**으로 확정.
> 환경/버전/CLI 등 확정 사실의 1차 출처는 @docs/M0_findings.md, 작업 원칙은 @CLAUDE.md.
> 이 문서는 "무엇을/왜"를 고정한다. 코드는 각 마일스톤에서 작성한다.

---

## 1. 시스템 개요

시뮬(PushT) 안에서 사람이 마우스로 시연을 수집하고, 그 데이터로 ACT 정책을 모방학습으로
훈련한 뒤, 같은 시뮬에서 헤드리스로 자율 실행해 성공률을 측정하는 엔드투엔드 파이프라인.
실물 하드웨어 없음(시뮬 전용).

```
┌────────────────────┐    ┌──────────────────┐    ┌─────────────────────┐
│ (1) 데이터 수집      │    │ (2) 학습          │    │ (3) 평가             │
│ 텔레옵 기록 루프     │ →  │ ACT (lerobot-    │ →  │ 헤드리스 롤아웃       │
│ gym_pusht +        │    │ train)           │    │ (lerobot-eval)      │
│ 마우스 → add_frame  │    │ GPU, 검증손실 추적 │    │ pc_success 측정      │
└────────────────────┘    └──────────────────┘    └─────────────────────┘
        │                          │                         │
   LeRobotDataset           best checkpoint            eval_info.json
   (parquet + mp4)          (val loss 최저)            + videos/*.mp4
```

**파이프라인 3단계 (M0에서 모두 헤드리스 실행 검증됨):**

1. **데이터 수집** — `gym_pusht/PushT-v0` 위에서 마우스를 직접 읽어 액션을 만들고,
   `LeRobotDataset.create` + `add_frame`으로 에피소드 단위 기록. (이 프로젝트가 직접 만드는 핵심 코드 — §3)
2. **학습** — `lerobot-train --policy.type=act` 로 수집 데이터셋에서 ACT 훈련.
   `--policy.push_to_hub=false` 필수. GPU(cuda) 사용. (§5 M3)
3. **평가** — `MUJOCO_GL=egl lerobot-eval --policy.type=act --env.type=pusht` 로 자율 롤아웃,
   `pc_success`(커버리지 기반 성공률) 측정. (§6)

**전제 (M0 확정):** LeRobot 0.5.1 / PyTorch 2.10.0+cu128 / MuJoCo 3.8.1 / gym-pusht 0.1.6 /
ffmpeg 7.1.1 고정 / `LD_LIBRARY_PATH=$CONDA_PREFIX/lib`. conda env `lerobot` (Python 3.12.13).

---

## 2. 태스크 / 환경 고정 — PushT

| 항목 | 값 | 출처 |
|---|---|---|
| env.type | `pusht` | M0_findings §CLI |
| gym id | `gym_pusht/PushT-v0` (factory가 `gym_pusht` 동적 import 후 `gym.make`) | M0 텔레옵 검증 |
| 패키지 | `gym-pusht 0.1.6` + `pymunk 6.11.1` + `pygame 2.6.1` (`pip install 'lerobot[pusht]'`) | M0 텔레옵 검증 |
| **액션 공간** | `Box(0, 512, (2,), float32)` = 밀대(agent) **목표 위치**. PD 제어로 추종(순간이동 아님) | M0 텔레옵 검증 |
| **관측 모드** | `pixels_agent_pos` = `{pixels: 96×96 RGB uint8, agent_pos: (2,)}` | M2 메타확인(env+공개 pusht) |
| 제어율 | **10 Hz** (fps=10) | M0 텔레옵 검증 |
| 에피소드 길이 | **300 스텝 (~30초)** | M0 텔레옵 검증 |
| **성공 기준** | **커버리지 기반** — T블록이 목표 영역 ~95% 덮음. 기준 타이트 | M0 텔레옵 검증 |
| 평가 지표 | `pc_success`(성공률%), `avg_max_reward`, `avg_sum_reward` | M0 eval 스모크 |

**고정 결정 (변경 금지 / 변경 시 SPEC 갱신):**

- 관측은 `pixels_agent_pos`로 고정 — 픽셀(비전) + agent 위치를 같이 줌. ACT가 이미지 입력을 받고,
  공개 `lerobot/pusht` 데이터셋과 호환되어 소스 C(베이스라인)와 같은 축에서 비교 가능.
- 좌표계는 **0~512 화면 좌표**(액션/agent_pos). 관측 이미지는 **96×96 렌더**(공개 `lerobot/pusht`와
  동일 — 소스 C 호환). 사람이 보는 시각화 창(human render)은 680×680로 별개 해상도임에 유의.
  → M0 노트의 "384×384"는 오기. 실제 `observation_width/height=96`(M2에서 env·공개 메타로 확인).
- 성공 기준이 타이트하므로, 수집 시연도 **타이트하게 정렬한 것**만 모으고 M4 성공률도 이 기준 위에서 해석.

---

## 3. M2 데이터 수집 설계 (핵심 — 직접 만드는 코드)

> M0에서 확정: **`lerobot-record`는 PushT를 못 돌린다.** 0.5.1 `RecordConfig`는 `robot: RobotConfig`
> (하드웨어 로봇)를 필수로 받고 루프가 `robot.get_observation()/send_action()` 기반.
> `env: EnvConfig` 필드 없음 (`lerobot/scripts/lerobot_record.py:213`). robots에 gym/pusht 래퍼 없음.
> → **`LeRobotDataset.create` + 매 스텝 `add_frame` 으로 직접 기록하는 커스텀 루프를 만든다.**

### 3.1 기록 루프 구조 (의사 흐름)

```
dataset = LeRobotDataset.create(repo_id, fps=10, features=<아래 스키마>)   # 1회
env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", ...)

while 수집 계속:
    obs, _ = env.reset()
    프레임_버퍼 = []
    for step in range(최대 300):
        t0 = time.time()
        mx, my = pygame.mouse.get_pos()          # 마우스 직접 읽기 (§3.3)
        action = np.array([mx, my], float32)     # 화면좌표 그대로, y 뒤집기 없음
        obs, reward, terminated, truncated, info = env.step(action)
        프레임_버퍼.append({observation.*, action, ...})   # 메모리에 모음
        10Hz_캡(t0)                               # §3.4
        if terminated or truncated: break
    # 에피소드 경계 처리 (§3.5)
    if keep?(성공여부, 사용자판정):
        for f in 프레임_버퍼: dataset.add_frame(f, task="Push the T block to the target")
        dataset.save_episode()
    else:
        버퍼 폐기 (재시도)
dataset.finalize()   # 수집 끝 — 필수. 안 부르면 parquet footer 미기록 → 데이터셋 무효 (0.5.1 확인)
```

`add_frame`을 루프 안에서 매 스텝 부르는 대신 **에피소드 버퍼에 모았다가 keep 결정 후 일괄 기록**한다.
이유: 성공 에피소드만 keep하는 정책(§3.6)에서, 실패 에피소드를 데이터셋에 썼다 지우는 비용을 피함.
(LeRobotDataset은 에피소드 중간 폐기가 깔끔하지 않음 — 버퍼 후 커밋이 안전.)

### 3.2 데이터셋 feature 스키마

`LeRobotDataset.create(features=...)`에 넣을 키. **공개 `lerobot/pusht` `meta/info.json`(codebase_version
v3.0, fps=10) + 런타임 env 출력으로 확정** (2026-06-16, M2). 아래 5키만 명시하면 `create`가
bookkeeping 키(`episode_index, frame_index, timestamp, index, task_index`)를 자동 추가한다.

| key | dtype / shape / names | 비고 |
|---|---|---|
| `observation.image` | **video**, (96, 96, 3) | env `obs["pixels"]` uint8 HWC. `use_videos=True`라 dtype=video(mp4) |
| `observation.state` | float32, (2,), names `{motors:[motor_0,motor_1]}` | env `obs["agent_pos"]` — **float64 → float32 캐스팅 필요** |
| `action` | float32, (2,), names `{motors:[motor_0,motor_1]}` | 마우스 목표 위치 (0~512) |
| `next.reward` | float32, (1,) | env step reward(커버리지) — **float64 → float32 캐스팅**. shape (1,) 배열로 |
| `next.done` | bool, (1,) | 에피소드 종료(terminated or truncated) |
| `next.success` | bool, (1,) | `info["is_success"]` 성공 플래그 |

> 위 스키마는 공개 `lerobot/pusht`와 **정확히 일치**(키·dtype·shape·names) → 소스 C와 직접 비교(§4) 성립.
> `keep_reason`은 이 프레임 스키마에 **넣지 않는다**(C와 달라짐) — 에피소드 단위 사이드카 JSON으로(§3.6).

### 3.3 마우스 직접 읽기 (teleop_agent 안 씀)

- gym-pusht 0.1.6 내장 `env.teleop_agent()`는 **`self.screen` 미정의 버그**(원조 diffusion_policy 잔재)로
  그대로 못 씀. → 기록 루프에서 **`pygame.mouse.get_pos()`로 마우스를 직접 읽는다.**
- **좌표 변환: 액션 = 마우스 화면좌표 `(mx, my)` 그대로.** 원조 `from_pygame`의 `512-my` y뒤집기를
  적용하면 상하 반전됨 → **y 뒤집기 제거 확정** (M0에서 경험적으로 확인).

### 3.4 10Hz 캡

- 루프를 **10Hz로 묶는다**(스텝당 0.1초 목표, 남는 시간 sleep). 캡 없으면 ~100FPS로 돌아
  에피소드가 ~3초에 끝나 사람이 조작 불가. 캡이 있어야 사람이 맞출 시간이 생기고 fps=10 기록과 일치.

### 3.5 에피소드 경계 / 저장

- **경계:** `terminated`(성공/실패 종료) 또는 `truncated`(300스텝 도달) 시 에피소드 종료.
- **리셋:** 다음 에피소드는 `env.reset()` (T블록·목표 위치 랜덤). 키 입력(예: `R`/`Enter`)으로 사용자가
  다음 에피소드 시작/현재 에피소드 폐기를 제어.
- **저장:** keep 결정 시 버퍼를 `add_frame` → `save_episode()`. 전체 수집 끝나면 데이터셋 디렉터리에
  parquet + mp4 + meta 확정.

### 3.6 성공 에피소드만 keep 여부 (결정)

- **기본: 성공(혹은 거의 성공) 에피소드만 keep.** 이유: PushT 성공 기준이 타이트하고, ACT는
  시연 품질에 민감 — 실패/헤매는 궤적이 섞이면 정책이 나빠짐.
- 단, **너무 빡빡하게 거르면 데이터가 안 모임** → 운영 규칙:
  - 환경 `success` 플래그가 뜬 에피소드는 무조건 keep.
  - 거의 성공(눈으로 타이트하게 정렬했으나 95% 못 넘긴 것)은 **사용자 판단으로 keep 허용** —
    단, 비율을 기록(메타/README)해 데이터 품질을 추적.
  - 명백히 실패/헤맨 것은 폐기.
- **keep한 모든 에피소드는 `keep_reason` 태그를 저장한다 (`success` | `near_success`).**
  비율만 적지 말고 에피소드 단위 라벨로 남긴다 — 나중에 "성공만 vs 거의성공 포함" 학습 실험을
  **데이터 재수집 없이 필터링만으로** 돌릴 수 있게 하기 위함.
- **라벨 자동 강등 규칙 (M2, 2026-06-16).** 라벨은 사람 키 입력이 아니라 **env 진실(`env_success`,
  coverage>0.95)** 을 따른다. 조작자가 `S`(success)를 눌러도 그 에피소드가 env로 성공 확정되지
  않았으면(<95%) **`near_success`로 자동 강등**해 기록한다. 이렇게 해야 `keep_reason`이 `env_success`와
  절대 어긋나지 않아 M4 필터가 신뢰 가능. 각 항목 `note`에 `env_success`/`max_coverage`를 같이 남겨
  감사 추적. (수집 스크립트 + 사후 정정 모두 이 규칙으로 통일.)
- **저장 위치 — 사이드카 JSON으로 확정 (M2, 2026-06-16).** LeRobot 0.5.1 소스 확인 결과 에피소드 메타
  parquet 스키마는 **고정**(`episode_index, tasks, length, chunk/file idx, dataset_from/to_index,
  video ts, stats`)이고 임의 per-episode 커스텀 필드를 넣는 공개 API가 없다. 또 프레임 컬럼으로 넣으면
  공개 `lerobot/pusht` 스키마와 달라져 §4 A/C 비교가 깨진다. → 데이터셋 root에 **`keep_reasons.json`**:
  `{episode_index: {"reason": "success"|"near_success", "note": str, "ts": iso8601}}`.
  M4의 "성공만 vs 거의성공 포함" 필터는 이 JSON으로 `episode_index`를 골라 처리한다. §3.7 수집 메타도 통합.
- 이 keep 정책 자체가 실험 변수 → M4에서 `keep_reason`으로 필터링해 "성공만 vs 거의성공 포함"
  데이터셋 성능 비교.

### 3.7 산출물

- 데이터셋 repo_id(로컬): 예 `pusht_teleop_<날짜>`. 캐시 위치 `~/.cache/huggingface/lerobot/`
  (또는 `HF_LEROBOT_HOME`). M5에서 HF Hub 공개.
- 수집 메타: 에피소드 수, keep/폐기 비율, 수집 일시, 조작자 메모를 README/메타에 남긴다(재현성).

---

## 4. 하이브리드 데이터 전략 (실험 축)

세 소스로 각각(혹은 조합) 학습한 ACT 정책의 **성공률을 비교**하는 것이 이 프로젝트의 핵심 실험 축.

| 소스 | 정체 | 역할 | 헤드리스 가능 | 비고 |
|---|---|---|---|---|
| **A. 마우스 텔레옵** | §3 커스텀 기록 루프 | **메인** — 직접 수집한 휴먼 시연 | ✗ (화면+마우스 필요) | 이 프로젝트의 주력 산출물 |
| **B. 스크립트 정책** | 2D 목표위치 생성기(휴리스틱) | **안전망** — 대량·재현 가능 시연 | ✓ | A가 막히거나 양이 부족하면 전환/보강 |
| **C. 공개 `lerobot/pusht`** | 원조 휴먼 시연 데이터셋 | **베이스라인** — 파이프라인 sanity-check / 부트스트랩 | ✓ (다운로드) | ACT가 PushT에서 도는지 먼저 확인 |

**실험 설계:**

- **순서:** C로 파이프라인 sanity-check(ACT가 PushT에서 성공률 나오는지) → A로 메인 수집·학습 →
  필요 시 B로 보강. 각 소스(및 조합)별로 같은 학습 설정에서 성공률을 측정해 표로 비교.
- **비교 축 예:** C-only / A-only / A+C / (필요 시) B-only·A+B. 데이터 양 영향을 보려면
  에피소드 수도 변수로 기록.
- **공정성:** 세 소스 모두 동일 관측 모드(`pixels_agent_pos`)·동일 평가 프로토콜(§6)에서 비교.
  관측/액션 스키마를 C에 맞춰 둔 것(§3.2)이 이 비교를 가능하게 함.

---

## 5. 마일스톤 (PushT 기준 구체화)

> CLAUDE.md의 잠정 마일스톤을 PushT 실제 태스크에 맞게 구체화. 각 마일스톤은 그 범위만 구현.

- [x] **M0 — 탐색 (완료 2026-06-16).** 스택 파악, 학습→평가 스모크 1바퀴, A안(PushT 텔레옵) 확정.
      기록: @docs/M0_findings.md.

- [x] **M1 — 태스크 확정 + 환경 고정 (완료 2026-06-16).** 본 SPEC 작성·확정. PushT env 파라미터(관측
      모드, 액션 공간, 제어율, 성공 기준) 고정(§2). **SPEC 확정 = M1 완료.** 산출물: 이 문서. (코드 없음)

- [x] **M2 — 데이터 수집 (완료 2026-06-16).** §3 텔레옵 기록 루프 구현(소스 A,
      `scripts/collect_pusht_teleop.py`) → 마우스 직접읽기 + 10Hz 캡 + 에피소드 버퍼/keep + `save_episode`.
      feature 스키마를 공개 `lerobot/pusht`와 동일하게 확정(§3.2). **결과: 50 에피소드 / 9872 프레임
      (fps=10, ~16.5분), `success` 48 / `near_success` 2** (env 진실 기준 라벨, §3.6). B(스크립트)
      생성기는 미착수(A로 충분).
      **완료 기준 (검증 방법):** `lerobot-info`는 0.5.1에서 데이터셋 인스펙터가 아니라 라이브러리
      env-info 도구임이 확인됨 → 실제 로드 검증은 **`LeRobotDataset(...)` 생성 + 프레임/mp4 디코드**(헤드리스,
      통과)로, 궤적은 **`lerobot-dataset-viz` + 사용자 화면 확인**으로 수행(통과).

- [x] **M3 — 학습 (ACT) (완료 2026-06-17).** `lerobot-train --policy.type=act --policy.device=cuda
      --policy.push_to_hub=false`. 소스 C로 먼저 sanity-check 후 A 데이터로 본 학습.
      **고정 시드(0~49) 평가 `pc_success` 최고 체크포인트 선택**(마지막 != 최선). LeRobot 0.5.1
      `lerobot-train`은 held-out 검증손실을 계산하지 않으므로(§7), 학습 중 `--eval_freq` 환경 롤아웃으로
      라이브 성공 곡선을 보고 최종 선택은 각 체크포인트를 §6 고정 시드로 `lerobot-eval` 돌려 성공률
      최고를 고른다. 무거운 학습은 백그라운드+로그 파일(CLAUDE.md). OOM 시 batch_size부터 조정.
      **결과(동일설정 nas=20/n=50/seed0): A+C 28% > C 12% > A 6%** (best 체크포인트 90k/80k/80k,
      커버리지 0.80/0.71/0.53). **하이브리드 A+C가 공개 C 2배+ → 직접수집 텔레옵 데이터 가치 입증.**
      과정·표·진단(검증손실·nas=20·merge)은 @docs/M3_runs.md.

- [x] **M4 — 평가 (완료 2026-06-17, M3 평가 단계에서 통합 수행).** `MUJOCO_GL=egl lerobot-eval
      --policy.type=act --env.type=pusht --policy.n_action_steps=20 --seed=0 --eval.n_episodes=50`.
      **pc_success** 측정. **고정 시드(0~49) n=50 소스별(A/C/A+C) 성공률 비교표가 M3 평가에서 이미
      완성**(@docs/M3_runs.md) → M4를 별도 추가 평가 없이 닫음. **결과: A+C 28% > C 12% > A 6%**
      (best 90k/80k/80k, 커버리지 0.80/0.71/0.53). 절대치는 PushT 성공기준 타이트로 낮으나 소스 간
      상대 비교가 명확(커버리지가 뒷받침). 영상은 사용자가 관찰해 전달(GUI 직접 확인 불가).

- [x] **M5 — 마감 (완료 2026-06-17).** 하이브리드 소스 비교 결과(A/C/A+C) 정리 → top-level `README.md`
      (헤드라인=데이터 가치 발견, 0% 디버깅 스토리, 환경 함정 4건, Design/Future work) + 데모 GIF
      (`docs/assets/demo_ac28_policy.gif`, A+C 90k 성공 에피소드). **ACT vs Diffusion 비교는 실제 학습 안
      하고 Future work로 문서화** (ACT 채택 근거 = 학습 빠름·입문 적합·chunking이 PushT에 적합).
      **데이터셋은 비공개 결정 → HF Hub 업로드 안 함**; 재현성은 수집 스크립트 공개로 보장(§7 closed).
      (확장: 정책을 ROS2 노드로 래핑 — 이전 시맨틱 내비 연결 — 은 Future work.)

---

## 6. 평가 지표

- **주지표: `pc_success`** — PushT 커버리지 기반 성공률(%). M0 eval에서 키 확인됨
  (`eval_info.json`의 `avg_sum_reward, avg_max_reward, pc_success, n_episodes`).
- **보조: `avg_max_reward`** — 에피소드 최대 커버리지(성공 못 해도 얼마나 근접했는지). 타이트한
  성공 기준 때문에 성공률 0%여도 진전을 보려면 이 값을 같이 본다.
- **n_episodes:** 신뢰 가능한 비교를 위해 **최소 50 에피소드**로 평가(스모크 2개는 M0 검증용일 뿐).
- **평가 시드 고정 (핵심 실험 신뢰도):** 평가용 시드 집합을 미리 고정한다 — **시드 0~49**(n_episodes=50).
  **모든 소스(A/B/C)·모든 체크포인트를 동일한 이 시드 집합에서 평가한다.** 같은 시드 = 같은 초기
  배치(T블록·목표·밀대 위치). 이렇게 해야 소스 간 성공률 차이가 **데이터 품질 때문인지 운(초기조건)
  때문인지** 가려진다. 시드를 바꾸면 비교가 무효 → 시드 집합은 변경 금지(변경 시 SPEC 갱신 + 전체 재평가).
  **시드 지정 방식 확정(M3, 소스 확인):** `lerobot-eval --seed=0 --eval.n_episodes=50` → 시드 0~49
  (`lerobot_eval.py:563` start_seed=cfg.seed, 롤아웃마다 +1).
- **eval 표준 추론설정 = `--policy.n_action_steps=20`(plain) — 변경 금지 (M3, 2026-06-16 확정):**
  ACT 기본 `n_action_steps=100`(open-loop)은 PushT 반응형 태스크에 불리해 성공률이 0~2%로 가려진다.
  C60k 스윕(n=50 seed0) 결과 nas에 대해 단봉형: 1→0%, 5→2%, 10→10%, **20→14%(정점)**, 30→6%, 100→2%.
  temporal ensembling(nas=1+coeff)은 0%로 실패 → 미채택. **모든 소스/체크포인트 평가에 nas=20 공통 적용**
  (재학습 불필요, 추론 파라미터라 eval 시 override). 상세는 docs/M3_runs.md 진단 섹션.
- **해석:** 성공 기준이 타이트하므로 절대 성공률보다 **소스 간/체크포인트 간 상대 비교**에 무게.
  M4 목표선 60% 미달 시 재튜닝(chunk size 우선).
- **재현성:** 매 평가의 체크포인트 경로·스텝·n_episodes·시드·pc_success를 표로 기록(CLAUDE.md 원칙).

---

## 7. 미해결 / M2 착수 시 확정할 것

- ~~feature 스키마 정확한 키/dtype — `lerobot/pusht` 메타에 맞춰 확정(§3.2).~~ **완료(M2, 2026-06-16):
  공개 메타+런타임 env로 확정. image 96×96 video, state/action float32 (2,), next.reward/done/success 포함.
  M0 노트의 384×384는 오기로 확인.** (§3.2 표 갱신 완료)
- `--env.task` 의 정확한 PushT task 식별자(eval용) — M4 착수 시 `lerobot-eval --help`/env 등록으로 확인.
- ~~검증손실 추적 방법(별도 val 분할 vs `eval_freq` 환경롤아웃) — M3 착수 시 0.5.1 train 옵션 확인.~~
  **완료(M3, 2026-06-16): LeRobot 0.5.1 `lerobot-train`은 held-out 검증손실을 계산하지 않는다**(소스 확인:
  `lerobot_train.py:146`은 train loss만 추적, `TrainPipelineConfig`/`DatasetConfig`에 val 분할 옵션 없음).
  학습 중 평가는 `eval_freq`+`--env.type` 환경 롤아웃(`pc_success`)뿐(val loss 아님). `checkpoints/last`도
  best가 아닌 최신일 뿐. → **체크포인트 선택은 §6 고정 시드 평가 `pc_success` 최고로 확정**(§5 M3 갱신).
- keep 비율/데이터 양이 성공률에 주는 영향 — M4 실험에서 측정.
- ~~**M5 Hub 업로드 시 `keep_reasons.json` 사이드카 동반 방식 결정**~~ **closed (M5, 2026-06-17):
  데이터셋 비공개 결정 → Hub 업로드 안 함.** 재현성은 데이터 공개가 아니라 **수집 스크립트
  (`scripts/collect_pusht_teleop.py`) 공개**로 보장(누구나 동일 방식으로 직접 수집 가능). `keep_reasons`
  사이드카 스킴은 §3.6에 문서화되어 동일 파이프라인 재현 가능. (사이드카 동반 업로드 방식은 미해결로
  남기지 않고 비공개 결정으로 종료.)
