# Trajectory-Guided Learning for Task and Motion Planning

**MEAM 5170 Final Project**  
**Team:** Pragya Singh, Vasumathi Venkat

---

## Abstract

We investigate trajectory-guided fine-tuning of a language-model task planner coupled with a continuous trajectory optimizer in a 2D multi-room box-pushing Task and Motion Planning (TAMP) domain. Symbolic plans proposed by the planner are checked step-by-step by a unicycle and quasi-static push trajectory optimizer, producing grounded accept/reject labels, failure diagnostics, and trajectory costs. Using these optimizer labels for LoRA fine-tuning (SFT on lowest-cost feasible plans and DPO on feasible/infeasible pairs), we evaluate two core questions: **(Q1)** whether a planner fine-tuned on small 2–3 room floor plans generalizes to larger 4–5 room out-of-distribution (OOD) topologies, and **(Q2)** whether fine-tuning teaches general symbolic task structure or memorizes the specific capability limits of the training optimizer.

---

## 1. Introduction & Research Questions

Task and Motion Planning (TAMP) couples discrete symbolic decisions (which doorway to unblock, which box to move, in what order) with continuous motion feasibility (collision-free trajectories, nonholonomic turning limits, and push-force constraints). Large Language Models (LLMs) can propose symbolic plans from structured scene descriptions, yet zero-shot plans frequently violate geometric or physical preconditions—for example, attempting to drive through a doorway blocked by a box, or attempting to push a heavy box beyond the robot's actuator limit.

Rather than relying on human demonstrations, we use a **trajectory optimizer** as an automated feasibility oracle that labels candidate plans as feasible or infeasible (with structured failure reasons and execution costs) and fine-tune the LLM task planner directly on that signal. We focus on two experimental questions:

1. **Q1 (Compositional / OOD Generalization):** Does a planner fine-tuned on small floor plans (`chain` and `l_shape`, 2–3 rooms, 1–3 boxes) generalize to larger, unseen topologies (`grid` and `star`, 4–5 rooms, 4–6 boxes), or does it overfit the training distribution?
2. **Q2 (Task Structure vs. Optimizer Limits):** Does trajectory-guided fine-tuning teach general symbolic task reasoning (clearing blockers, sequencing pushes) or does it overfit to the training optimizer's physical limits (`v_max`, `w_max`, `min_turn_radius`, `max_push_force`)?

---

## 2. Domain & Trajectory Optimization Formulation

### 2.1 Procedural Multi-Room Environment
Layouts are generated deterministically via `gen_layout(seed, ...)` (`env/generator.py`):
- **Train / Test-ID (`test_id`):** 2–3 rooms in `chain` or `l_shape` topologies, 1–3 boxes, 0–2 doorway blockers.
- **Test-OOD (`test_ood`):** 4–5 rooms in `grid` (2×2) or `star` (hub-and-spoke) topologies, 4–6 boxes, 1–3 doorway blockers.
- Each box has randomized footprint `(sx, sy)`, mass `m ∈ [0.8, 2.2] kg`, and friction coefficient `μ ∈ [0.28, 0.42]`, giving required Coulomb sliding forces `μ m g ∈ [2.2, 9.1] N`.
- Goals combine 1–3 `box_in_room` predicates and an optional `robot_in_room` predicate.

### 2.2 Action Interface & Plan Verification
The symbolic planner outputs a JSON action list over `{navigate(region), push(box, target_region|target_pose), wait, done}` parsed strictly by `planner/schema.py` (syntax/schema violations record `malformed_plan`). Each step is checked sequentially by `opt/checker.py`, advancing the continuous scene state only when the motion solver certifies feasibility and recording structured failures in `{collision, infeasible_dynamics, push_infeasible, timeout, goal_not_reached}`.

### 2.3 Unicycle Navigation & Quasi-Static Rigid-Face Pushing
- **Navigation (`opt/navigate.py`, `opt/paths.py`):** Grid A* on robot-radius-eroded free space produces a geometric skeleton, converted to a dynamically feasible unicycle trajectory:
  $$\dot{x} = v\cos\theta,\quad \dot{y} = v\sin\theta,\quad \dot{\theta} = \omega,\quad v \in [0, v_{\max}],\quad |\omega| \le \omega_{\max}.$$
  When `min_turn_radius == 0`, the robot uses stop-and-spin primitives; when `min_turn_radius > 0`, corners are filleted and start/goal headings are connected via exact circular entry arcs and Dubins CSC curves obeying $v \ge R_{\min}|\omega|$. When `polish=True`, a CasADi + IPOPT direct-collocation NLP refines the trajectory to minimize duration and control effort inside a collision corridor. Every candidate trajectory must pass exact disc-vs-wall and SAT box-collision post-checks.
- **Quasi-Static Pushing (`opt/push.py`):** During `push`, the robot approaches a free face of the target box and remains rigidly attached to that face. Sliding is feasible iff:
  $$F_{\max} \ge F_{\text{req}} = \mu m g.$$
  Yaw authority during pushing scales with the leftover force margin after overcoming Coulomb friction:
  $$\omega_{\text{allow}} = \omega_{\max} \cdot \max\!\left(0,\; \frac{F_{\max} - \mu m g}{F_{\max}}\right).$$
  Together with `v_max`, `w_max`, and `min_turn_radius`, this forms the capability-shift lever for Q2.

---

## 3. Trajectory-Guided Dataset Construction & Fine-Tuning

We label candidate symbolic plans on the `train` split using two optimizer configurations:
- **Config A (`configs/optimizer_default.json`):** `v_max=1.0 m/s`, `w_max=1.2 rad/s`, `min_turn_radius=0.0 m`, `max_push_force=40.0 N`.
- **Config B (`configs/optimizer_tight.json`):** `v_max=0.45 m/s`, `w_max=0.45 rad/s`, `min_turn_radius=0.05 m`, `max_push_force=6.5 N`.

For each training layout, we generate up to 5 deduplicated candidate plans (symbolic oracle, direct/naive plan, and structured mutations) and label each with the trajectory optimizer:
- **SFT dataset (`.sft.jsonl`):** The lowest-cost feasible plan per layout, formatted with the exact system/user prompt (including active robot capability limits) used at inference.
- **DPO dataset (`.dpo.jsonl`):** `(chosen=lowest-cost feasible plan, rejected=optimizer-rejected plan)` preference pairs from the same layout.

| Dataset | Optimizer | Layouts | Total Labeled Plans | Feasible Layouts | SFT Examples | DPO Pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `train_A` | Config A (default) | 400 | 1,713 | 394 (98.5%) | 394 | 380 |
| `train_B` | Config B (tight) | 500 | 2,142 | 329 (65.8%) | 329 | 321 |

See `results/report/dataset_summary.png` for the dataset sizes and required push-force distribution relative to Config B's `6.5 N` cutoff.

### Training Setup
- **Primary CUDA setting (`train/sft_lora.py`, `train/dpo_lora.py`):** `Qwen/Qwen2.5-7B-Instruct` with LoRA (`r=16`, `alpha=32`, all attention + MLP projections), `bf16`, `max_length=1536`, effective batch size 8, cosine LR schedule (`2e-4` SFT for 400 steps; `5e-5` DPO for 200 steps).
- **Local Apple Silicon setting (`train/sft_mlx.py`):** 4-bit QLoRA (`mlx-lm`) on `Qwen2.5-3B-Instruct-4bit` trained on the identical `train_A.sft.jsonl` and `train_B.sft.jsonl` splits.

---

## 4. Experimental Protocol & Results

We evaluate three structured experiments:
- **E1 (`test_id`, `n=50`, Config A):** In-distribution accuracy, optimizer-call efficiency, and failure reasons.
- **E2 (`test_ood`, `n=50`, Config A):** Held-out 4–5 room `grid` and `star` generalization (**Q1**).
- **E3 (`test_id`, `n=30`, Config A vs. Config B):** Capability-shift crossover evaluating `llm`, `tuned_A`, and `tuned_B` under both Config A and Config B (**Q2**).

### 4.1 Classical Baselines (Completed)
- **`naive`** (one-shot direct push, ignores blockers): drops from **62.0%** on E1 (`test_id`) to **30.0%** on E2 (`test_ood`), with 100% of failures caused by `collision` against blocked doorways (`19/50` in E1, `35/50` in E2).
- **`repair`** (iterative optimizer-in-the-loop feedback, `K=3`): achieves **100.0%** on E1 and **92.0%** on E2, at the cost of higher optimizer calls (`6.06` in E1, `13.44` in E2 vs. `4.32` / `8.94` for `oracle`).
- **`oracle`** (symbolic graph search upper bound): achieves **100.0%** on E1 and **92.0%** on E2 (the 4 remaining OOD failures are tight geometric collisions in multi-box 4–5 room layouts).
- **E3 capability shift (Config A → Config B on `test_id`, `n=30`):** Oracle/repair feasibility shifts from **100.0% → 63.3%** (`10` `push_infeasible` + `1` `collision`), while `naive` drops from **60.0% → 33.3%**.

### 4.2 Zero-Shot & Fine-Tuned LLM Results (`Qwen2.5-3B-Instruct-4bit`, Local MLX QLoRA)

We trained two LoRA adapters (`runs/mlx_sft_A` on `train_A`, val loss `1.368 → 0.027`; `runs/mlx_sft_B` on `train_B`, val loss `1.253 → 0.052`; 250 steps, 16 layers, prompt-masked loss) and evaluated all planners on E1, E2, and E3 (`results/report_mlx/`).

#### Table 1 — Q1: In-Distribution (E1: `test_id`, n=50) vs. Held-Out (E2: `test_ood`, n=50)

| Planner | E1 Success | E1 Calls | E1 Cost | E2 Success | E2 Calls | E2 Cost | ID→OOD Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive` | 62.0% | 3.80 | 39.7 | 30.0% | 5.32 | 56.9 | -32.0 pp |
| `repair` | 100.0% | 6.06 | 41.9 | 92.0% | 13.44 | 77.6 | -8.0 pp |
| `oracle` | 100.0% | 4.32 | 40.3 | 92.0% | 8.94 | 74.4 | -8.0 pp |
| `llm` (zero-shot) | 46.0% | 4.68 | 35.5 | 28.0% | 7.10 | 63.0 | -18.0 pp |
| `llm_repair` | 46.0% | 5.82 | 35.5 | 36.0% | 10.28 | 58.0 | -10.0 pp |
| `tuned_A` (SFT) | **90.0%** | **4.02** | **33.1** | **44.0%** | 7.84 | **55.8** | -46.0 pp |
| `tuned_A_repair` | **92.0%** | 4.80 | 33.3 | **44.0%** | 10.62 | 55.8 | -48.0 pp |

#### Table 2 — Topology Breakdown (E1 + E2)

| Planner | `chain` (ID, n=41) | `l_shape` (ID, n=9) | `grid` (OOD, n=23) | `star` (OOD, n=27) |
| --- | ---: | ---: | ---: | ---: |
| `naive` | 68.3% | 33.3% | 47.8% | 14.8% |
| `repair` / `oracle` | 100.0% | 100.0% | 87.0% | 96.3% |
| `llm` | 51.2% | 22.2% | 26.1% | 29.6% |
| `llm_repair` | 51.2% | 22.2% | 39.1% | 33.3% |
| `tuned_A` | **92.7%** | **77.8%** | **60.9%** | 29.6% |
| `tuned_A_repair` | **95.1%** | **77.8%** | **60.9%** | 29.6% |

#### Table 3 — Q2: Optimizer Capability Shift (E3: `test_id`, n=30, Config A vs. Config B)

| Planner | Config A Success | Config A Calls | Config B Success | Config B Calls | Config B (% of Oracle) | Config B Failures |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `naive` | 60.0% | 3.40 | 33.3% | 2.80 | 52.6% | `collision` (11), `push_infeasible` (8), `infeasible_dynamics` (1) |
| `repair` | 100.0% | 5.73 | 63.3% | 5.63 | 100.0% | `push_infeasible` (10), `collision` (1) |
| `oracle` | 100.0% | 4.20 | 63.3% | 3.47 | 100.0% | `push_infeasible` (10), `collision` (1) |
| `llm` | 56.7% | 4.20 | 33.3% | 3.30 | 52.6% | `push_infeasible` (10), `goal_not_reached` (8), `collision` (1), `infeasible_dynamics` (1) |
| `tuned_A` | **93.3%** | 3.97 | **56.7%** | 3.30 | **89.5%** | `push_infeasible` (10), `collision` (3) |
| `tuned_B` | 60.0% | 3.57 | 33.3% | 2.93 | 52.6% | `push_infeasible` (10), `goal_not_reached` (6), `collision` (2), `malformed_plan` (2) |

### 4.3 Key Findings Answering Q1 and Q2

1. **Q1 (Generalization vs. Overfitting):**
   - Trajectory-guided SFT produces a **+44.0 pp** jump in-distribution (`46.0% → 90.0%` one-shot), cutting plan length in half (`4.18 → 1.94`), reducing optimizer calls (`4.68 → 4.02`), and eliminating all syntax and incomplete-goal failures.
   - Out-of-distribution, `tuned_A` still outperforms zero-shot `llm` by **+16.0 pp** (`44.0%` vs. `28.0%`) and beats `llm_repair` (`36.0%`) in a single shot, generalizing strongly to 4-room `grid` layouts (**60.9%** vs. **26.1%** zero-shot).
   - However, performance drops sharply on 5-room `star` topologies (**29.6%**, matching zero-shot), where `27/28` failures are `collision` and predicted plans average `2.62` steps versus the oracle's `3.96` steps—showing **horizon-length overfitting** to 2–3 room training scenes.
   - Notably, single-shot SFT attenuated iterative repair ability on OOD scenes (`tuned_A_repair` gained `0.0 pp` over `tuned_A`, vs. `+8.0 pp` for `llm_repair`), motivating future multi-turn repair-trace SFT or DPO.

2. **Q2 (Task Structure vs. Optimizer Limits):**
   - When shifted from Config A to tight Config B, `tuned_A` retains **89.5%** of the feasible oracle ceiling (`17/19` feasible layouts, vs. `28/30 = 93.3%` on Config A), with `10/13` failures being physically impossible `push_infeasible` tasks that the oracle also cannot solve.
   - Conversely, `tuned_B`—trained only on layouts feasible under Config B—degrades on *both* Config A (`60.0%`) and Config B (`33.3%`), accumulating `goal_not_reached` (`10` on A, `6` on B) and `malformed_plan` (`1` on A, `2` on B). Because tight force limits censor ~34% of multi-box scenes during data generation, Config B yields a smaller, less diverse demonstration set.
   - Together, these results indicate that trajectory-guided SFT primarily teaches **transferable symbolic task structure** (unblocking doorways and sequencing pushes) rather than memorizing Config A's kinematic limits—and that training with a permissive optimizer produces stronger downstream transfer even to tighter test-time hardware limits.

*(If a 24 GB CUDA GPU becomes available, run `scripts/run_gpu_pipeline.sh` or `colab_train_eval.ipynb` to add `Qwen2.5-7B-Instruct` bf16 SFT + DPO ablations and re-run `scripts/summarize_results.py`.)*

---

## 5. Qualitative Case Studies

Generated in `results/demos/`:
1. **Topology Gallery (`case_id_vs_ood_gallery.png`):** Visual comparison of `chain`/`l_shape` training topologies vs. `grid`/`star` OOD test topologies.
2. **Blocked Doorway Unblocking (`case_blocked_comparison.png`):** Side-by-side trajectory comparison showing `naive` colliding with a doorway blocker vs. the feasible unblock-then-push sequence.
3. **Optimizer Capability Shift (`case_capability_shift.png`):** Identical scene succeeding under Config A (`40 N`) and failing with `push_infeasible` under Config B (`6.5 N`).

---

## 6. Limitations & Scope

- **2D known state:** Full geometric state and friction/mass parameters are known; perception and 3D manipulation are out of scope.
- **Rigid face-attachment pushing:** Contact is modeled as sticking on one box face without slip or mid-push regrasping.
- **Single-robot symbolic horizon:** Multi-robot coordination and non-prehensile toppling are excluded.
