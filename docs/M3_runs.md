# M3 학습 실행 기록 (재현성)

> **M3 완료 (2026-06-17).** ACT 학습 + 소스 비교 끝. **최종 결과(동일설정 nas=20/n=50/seed0):**
> **A+C 28%(best 90k, cov 0.80) > C 12%(80k, 0.71) > A 6%(80k, 0.53)** — 데이터량 A/C/A+C = 48/206/256판.
> **결론: 하이브리드 A+C가 공개 C 베이스라인을 2배+ 능가 → 직접 수집 텔레옵 데이터의 가치 입증(핵심 가설 확인).**
> 부수 확정: 검증손실 추적 부재→고정시드 성공률로 선택 / **eval 표준 추론설정 nas=20**(open-loop 100은 0% 가림) /
> 하이브리드는 0.5.1 다중 repo_id 불가→`lerobot-edit-dataset merge`. 표준 eval: `--policy.n_action_steps=20 --seed=0 --eval.n_episodes=50`.


> 학습마다 설정/시드/성공 곡선/체크포인트 경로를 기록한다. (CLAUDE.md 재현성 원칙)
> 체크포인트 선택 기준은 **§6 고정 시드(0~49, n=50) `lerobot-eval` `pc_success` 최고**(SPEC §5 M3).
> in-training `pc_success`(eval_freq 롤아웃, n=20)는 라이브 곡선 참고용일 뿐 — 선택 기준 아님.

## 공통 설정 (M3)

- 정책: ACT 프리셋(`chunk_size=100`, `n_action_steps=100`, `n_obs_steps=1`, AdamW `lr=1e-5`, LR 스케줄 없음,
  resnet18, `dim_model=512`, `kl_weight=10`). `--policy.type=act --policy.device=cuda --policy.push_to_hub=false`.
- env: `--env.type=pusht` (기본 `task=PushT-v0`, `obs_type=pixels_agent_pos`).
- 헤드리스 렌더: `MUJOCO_GL=egl`. `--seed=1000`(train + eval env). `--wandb.enable=false`.
- 출력: `outputs/m3/<run_id>/`, 로그: `outputs/m3/<run_id>.log`.

## 학습 실행 표

| run_id | source | repo_id | steps | batch | chunk | seed | save/eval_freq | best ckpt step | best pc_success (시드 0–49) | ckpt 경로 | 메모 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| m3_C_sanity | C (공개) | lerobot/pusht | 40000 | 8 | 100 | 1000 | 10000/10000 | (n=20) 전구간 0% | — | `outputs/m3/C_pusht_act_sanity/checkpoints/<step>/pretrained_model` | 짧은 sanity, 0%로 종료 → 100k 재학습으로 대체 |
| m3_C_100k | C (공개) | lerobot/pusht | 100000 | 8 | 100 | 1000 | 10000/5000 | (n=20, nas=100) 거의 0% — 추론설정 탓 | **80k → 12%** (nas=20, n=50 seed0) | `outputs/m3/C_pusht_act_100k/checkpoints/080000/pretrained_model` | 베이스라인 확정 ~10%대역. nas=100→0%는 open-loop 탓이었음(진단 섹션). nas=20 재평가가 진짜 수치 |
| m3_A_100k | A (텔레옵) | local/pusht_teleop_20260616 | 100000 | 8 | 100(nas20) | 1000 | 10000/5000 | (n=20,nas20) ~5–10% 진동 | **80k → 6%** (nas=20, n=50 seed0, cov 0.53) | `outputs/m3/A_pusht_act_100k/checkpoints/080000/pretrained_model` | 메인. 48 success/2 near. **C보다 약함**(데이터 1/2.6) |
| m3_AC_100k | A+C (하이브리드) | local/pusht_hybrid_AC | 100000 | 8 | 100(nas20) | 1000 | 10000/5000 | (n=20,nas20) 95k=30%·100k=20% | **90k → 28%** (nas=20, n=50 seed0, cov 0.80) | `outputs/m3/AC_pusht_act_100k/checkpoints/090000/pretrained_model` | **A+C > C (2배+)**. 데이터 가치 입증. merge 256ep/35522f |

## in-training pc_success 곡선 (eval_freq=10000, n=20, 참고용)

### m3_C_sanity (40k, batch8, seed1000)
| step | pc_success | avg_max_reward | avg_sum_reward | 메모 |
|---|---|---|---|---|
| 10000 | 0.0% | 0.283 | 25.6 | |
| 20000 | 0.0% | 0.355 | 28.3 | |
| 30000 | 0.0% | 0.376 | 33.5 | |
| 40000 | 0.0% | 0.396 | 40.1 | 곡선 단조 상승, plateau 전 (undertrained 의심) |

**해석:** pc_success 전 구간 0%지만 avg_max_reward(커버리지)가 0.28→0.40으로 단조 상승 →
파이프라인 정상 작동, 학습은 되고 있으나 40k로는 타이트한 성공 기준(95%) 미달. 40k에서도 곡선이
계속 오르는 중이라 **학습량 부족(ACT 기본 100k 대비 짧음)** 가능성이 큼. → C를 100k로 재학습해
성공률이 붙는지 확인 후 A와 동일 100k 예산으로 비교.

### m3_C_100k (100k, batch8, seed1000, eval n=20 every 5k)
pc_success: 5k~25k 0%, **30k=10%**, 35k~85k 0%, **90k=5%**, 95k~100k 0% (30k·90k는 노이즈로 판단).
커버리지(avg_max_reward): 0.29~0.36 → 50k~65k 0.49~0.57(최고 0.57@55k) → 이후 0.40~0.46 진동/하락.
**결론(확정):** 파이프라인 정상(커버리지 명확히 상승), 그러나 100k 끝까지 성공률 ~0%, plateau 도달 →
"학습량 부족" 가설 기각. ACT 기본 설정(`n_action_steps=100` open-loop)에서 PushT 타이트 성공기준
한계로 판단. 정확한 베이스라인 수치는 **§6 고정시드(0~49) n=50 재평가**로 확정 예정(후보: 30k/60k/90k/100k).

### m3_A_100k
| step | pc_success | avg_sum_reward | 메모 |
|---|---|---|---|
| _TBD_ | | | |

## 진단: "0%가 한계인지 버그인지" (2026-06-16)

**질문:** C 100k가 in-training eval에서 ~0% → ACT/PushT 한계? eval 버그? 학습설정 문제?

**프롱 1 (외부 정책 교차검증):** 공식 `lerobot/diffusion_pusht`를 우리 eval로 평가 시도 →
**0.5.1에서 로드 실패**(버전 드리프트, state_dict `pos_grid` [9,2] vs [144,2] size mismatch).
`pepijn223/*` pusht 정책들도 processor 파일 없는 구형식 → 패스. (프롱 2가 답을 줘서 불필요해짐.)

**프롱 2 (우리 C60k, `n_action_steps`만 변경, n=50 seed0):** ← 핵심
| n_action_steps | pc_success | avg_max_reward |
|---|---|---|
| 100 (기본 open-loop) | 2.0% | 0.394 |
| **10** | **10.0%** | **0.640** |
| 1 (앙상블 없음) | 0.0% | 0.099 |

**결론(확정):**
- **eval 정상** — 성공을 2%/10%로 감지(0% 고정 아님) → eval 버그 아님.
- **0%의 주범 = `n_action_steps=100` open-loop.** 10으로 낮추니 성공 2→10%, 커버리지 0.39→0.64.
  ACT 기본 100스텝 open-loop이 PushT 반응형 태스크에 불리했던 것. **"ACT/PushT 한계" 판단 기각.**
- `nas=1`(앙상블 없이 매스텝 재계획)은 붕괴 → 적정값 중간(~10) 또는 temporal ensembling 검토.
- **`n_action_steps`는 추론 파라미터 → 재학습 불필요, 재평가만.** 모든 소스(C/A) eval에 동일 적용해야 §4 비교 성립.
- 후속: nas 스윕(+temporal ensembling)으로 eval 추론설정 확정 → 그 설정으로 C 전 체크포인트 n=50 재평가(베이스라인) → A 학습.

**추론설정 스윕 (C60k, n=50 seed0):**
| 설정 | pc_success | avg_max_reward |
|---|---|---|
| nas=1 | 0% | 0.099 |
| nas=5 | 2% | 0.319 |
| nas=10 | 10% | 0.640 |
| **nas=20** | **14%** | **0.713** |
| nas=30 | 6% | 0.628 |
| nas=100(기본) | 2% | 0.394 |
| temporal ens. coeff=0.01 (nas=1) | 0% | 0.284 |
| temporal ens. coeff=0.1 (nas=1) | 0% | 0.228 |

**확정: eval 표준 추론설정 = `--policy.n_action_steps=20`(plain).** nas에 대해 단봉형, 20이 정점.
temporal ensembling은 실패(0%) → 채택 안 함. 이 설정을 C/A/모든 소스 평가에 **공통 적용**(§4 공정비교).
주: `n_action_steps`는 추론 파라미터라 평가 시 `--policy.n_action_steps=20`로 override(재학습 불필요).

## 고정 시드 평가 (best 선택 — authoritative, 시드 0–49, n=50)

> **시드 메커니즘 확인됨(소스):** `lerobot-eval`은 `--seed`를 start_seed로 써서 롤아웃마다 +1
> (`lerobot_eval.py:563`). → 시드 0~49 = **`--seed=0 --eval.n_episodes=50`**. (SPEC §6/§7 숙제 해결, M4 공용.)

### m3_C_100k 체크포인트별 pc_success — nas=20, n=50, seed0 (베이스라인 확정)
| ckpt step | pc_success | avg_max_reward | | ckpt step | pc_success | avg_max_reward |
|---|---|---|---|---|---|---|
| 10000 | 2% | 0.415 | | 60000 | **12%** | 0.687 |
| 20000 | 8% | 0.612 | | 70000 | 10% | 0.621 |
| 30000 | 8% | 0.593 | | 80000 | **12%** | 0.714 |
| 40000 | 10% | 0.685 | | 90000 | 10% | 0.675 |
| 50000 | 8% | 0.689 | | 100000 | 8% | 0.681 |

**C 베이스라인 확정:** ~10% 대역(커버리지 ~0.68). **best = 80k(12%, cov 0.714)** ≈ 60k(12%, 0.687).
주의: p≈0.1에서 n=50 노이즈 ±~4–5% → 8~12% 차이는 대부분 노이즈, 20k~100k 사실상 동급. eval_info: `outputs/m3/C_select/nas20_<step>/eval_info.json`.

### m3_A_100k 체크포인트별 pc_success — nas=20, n=50, seed0
| ckpt step | pc_success | avg_max_reward | | ckpt step | pc_success | avg_max_reward |
|---|---|---|---|---|---|---|
| 10000 | 2% | 0.318 | | 60000 | 6% | 0.472 |
| 20000 | 0% | 0.381 | | 70000 | 4% | 0.436 |
| 30000 | 0% | 0.382 | | 80000 | **6%** | **0.529** |
| 40000 | 2% | 0.438 | | 90000 | 2% | 0.463 |
| 50000 | 6% | 0.388 | | 100000 | 0% | 0.416 |

eval_info: `outputs/m3/A_select/nas20_<step>/eval_info.json`.

## A vs C 비교 (M3 결론, 동일 설정: nas=20 / n=50 / seed0)
| 소스 | best pc_success | 대표 성공률 | 대표 커버리지 | 데이터량 |
|---|---|---|---|---|
| C (공개 lerobot/pusht) | 12% (80k) | ~10% | 0.68 | 206판 / 25,650프레임 |
| A (텔레옵 직접수집) | 6% (80k) | ~4% | 0.45 | 48판 / 9,872프레임 |

**결론:** 동일 설정에서 **A < C.** 성공률 격차(4 vs 10%)는 노이즈(±~3%) 있으나 **커버리지 격차(0.45 vs
0.68)는 명확** → A 정책이 실제로 약함. 유력 원인 **데이터 양 부족(A=C의 약 1/2.6)**, + 휴먼 텔레옵 변동성.

### A 공정성 확인 — A best(80k) nas 스윕 (n=50 seed0, 2026-06-17)
| nas | pc_success | avg_max_reward |
|---|---|---|
| 10 | 4% | 0.382 |
| 20 | 6% | 0.529 |
| **30** | **10%** | 0.465 |

**판정:** A의 pc_success 자기최적 nas는 **~30(10%)** 으로 C(20)와 다름 → nas=20이 A에 약간 불리했음.
단 nas=30의 10%는 n=50 노이즈(±3~4%)가 크고, **저노이즈 신호인 커버리지는 A가 전 nas에서 0.47~0.53
으로 C(0.68~0.71)에 못 미침.** → 성공률만 보면 A(자기최적)≈C(노이즈 내 구분 불가)지만 **커버리지로는
A<C 명확.** 비교는 **공통 nas=20 유지**(A 6%/0.53 vs C 12%/0.71), A 자기최적(nas30, 10%)은 보조 기록.
**종합: A<C, 데이터량 원인 — 유지.** (성공률 절대격차는 작아짐.)

## 하이브리드 A+C (SPEC §4 실험축, 2026-06-17)

**방법 확인(소스):** LeRobot 0.5.1은 **다중 repo_id 학습 불가** (`make_dataset`이 `NotImplementedError
("The MultiLeRobotDataset isn't supported")`, factory.py:113; train config도 list repo_id 거부). →
**`lerobot-edit-dataset --operation.type merge`로 물리 합본 생성** 후 그 repo_id로 단일 학습.

**합본 생성 시 걸린 것 2개 (merge validate가 메타 완전일치 요구):**
1. `robot_type` 불일치 (A=`pusht_teleop` vs C=`unknown`) → A 사본(`local/pusht_teleop_20260616_rt`)에서
   `unknown`으로 패치(원본 A 불변).
2. features 메타 포맷 드리프트 (둘 다 v3.0이나 A=`info`키+no fps, C=`video_info`키+per-feat fps) →
   A 사본 features를 C 포맷으로 통째 교체(데이터는 동일 av1 96×96라 로더가 그대로 읽음).
- 명령: `lerobot-edit-dataset --new_repo_id=local/pusht_hybrid_AC --operation.type=merge
  --operation.repo_ids="['local/pusht_teleop_20260616_rt','lerobot/pusht']"`
- 결과: **`local/pusht_hybrid_AC` = 256 ep / 35,522 frames** (A 50/9872 + C 206/25650). 로드·디코드 검증 통과.

학습/평가는 C·A와 **완전 동일 설정**(100k/batch8/seed1000/save10k/eval5k, nas=20, eval n=50 seed0).

### A+C 체크포인트별 pc_success — nas=20, n=50, seed0
| step | pc_success | avg_max_reward | | step | pc_success | avg_max_reward |
|---|---|---|---|---|---|---|
| 10000 | 0% | 0.327 | | 60000 | 18% | 0.667 |
| 20000 | 8% | 0.486 | | 70000 | 20% | 0.654 |
| 30000 | 14% | 0.615 | | 80000 | 16% | 0.696 |
| 40000 | 12% | 0.638 | | **90000** | **28%** | **0.799** |
| 50000 | 20% | 0.684 | | 100000 | 22% | 0.771 |

### A/C/A+C 3점 비교 (확정, 동일설정 nas=20/n=50/seed0)
| 소스 | best pc_success | 커버리지 | 데이터량 |
|---|---|---|---|
| C (공개) | 12% (80k) | 0.71 | 206판 / 25,650f |
| A (텔레옵) | 6% (80k) | 0.53 | 48판 / 9,872f |
| **A+C (하이브리드)** | **28% (90k)** | **0.80** | 256판 / 35,522f |

**결론: A+C > C — 데이터 가치 입증.** 성공률 28% vs 12%(2배+), 커버리지 0.80 vs 0.71, 50k~100k 전구간이
C보다 위 → 노이즈 아님(p≈0.28에서 n=50 std~6%, 커버리지가 뒷받침). A 단독은 양 부족으로 약했으나(6%),
**C에 더하니 크게 개선** → 직접 수집 텔레옵 데이터의 유용성 확인(핵심 가설). 데이터 +24%치고 점프가 커
A가 상보적 다양성 기여로 추정. **best 하이브리드 체크포인트: AC 90k(28%)** `outputs/m3/AC_pusht_act_100k/checkpoints/090000`.
