# ScaleRL

**A workload-aware router for vLLM replicas that uses queue and prefix-cache
state to target lower tail time-to-first-token (TTFT), built for comparison
against standard routing baselines.**

The current implementation includes a CPU-only policy core and a narrow
OpenAI-compatible proxy for existing vLLM chat-completions replicas. The online
policy learns from streamed TTFT observations and falls back to least-queue
routing while it warms up. No model is downloaded. The policy makes no external
API calls; the proxy forwards requests only to the backend URLs it is configured
with.

The proxy tracks in-flight requests in its own process. It estimates prompt
tokens from text length unless the trusted caller supplies
`X-ScaleRL-Prompt-Tokens`; it does not tokenize prompts itself. vLLM does not
provide request-specific prefix hits through this proxy, so a trusted
tokenizer/cache-aware ingress must supply `X-ScaleRL-Prefix-Hits` as a JSON
mapping of replica IDs to cached prompt-token counts. Without those hints, the
prefix-aware signal is zero. Keep the proxy on a trusted network; these headers
are routing inputs, not verified vLLM telemetry.

The local tests need no hosted model/API, GPU, or vLLM installation. They use
mock replicas and verify routing/proxy behavior, not performance. No TTFT or
throughput improvement is claimed until this is benchmarked against live
replicas. Existing cache-eviction experiments remain as legacy work.

---

## LLM inference routing (current focus)

`scalerl.routing` provides least-queue, round-robin, prefix-aware, and online
learned policies. The online router fits a small per-replica CPU linear model
to measured TTFT, using prompt length, queue depth, and prefix-hit fraction. It
explores a small fraction of requests and uses least-queue routing until each
healthy replica has enough observations.

```python
from scalerl.routing import InferenceRequest, OnlineTTFTRouter, ReplicaState

router = OnlineTTFTRouter()
request = InferenceRequest(prompt_tokens=2048)
replicas = [
    ReplicaState("replica-a", queue_depth=3, prefix_hit_tokens=1024),
    ReplicaState("replica-b", queue_depth=1),
]
replica_id = router.select(request, replicas)

# Once that request completes, feed back measured time-to-first-token:
selected = next(replica for replica in replicas if replica.replica_id == replica_id)
router.observe(request, selected, ttft_ms=measured_ttft_ms)
```

Run the local proxy in front of existing replicas (no model/API subscription
or extra inference process required):

```bash
python serve_vllm_router.py \
  --replicas replica-a=http://localhost:8001,replica-b=http://localhost:8002 \
  --policy online
```

Send OpenAI-compatible `POST /v1/chat/completions` requests to port 8100. For
controlled baseline runs, select `--policy least-queue`, `--policy round-robin`,
or `--policy prefix-aware`. Queue depth is currently the proxy's local
in-flight count; multiple proxy workers would have independent counts. The
proxy learns only from streaming completions where it observes a generated SSE
delta. Run one proxy worker for this prototype. No live replica run has yet
validated performance.

For an automated comparison, the benchmark can construct each policy's proxy
in-process and send the same prompt workload sequentially to configured
replicas. Use a fixed prompt file (one prompt per line):

```bash
python benchmark_vllm.py \
  --compare-replicas replica-a=http://localhost:8001,replica-b=http://localhost:8002 \
  --model YOUR_VLLM_MODEL --prompt-file prompts.txt \
  --requests 100 --concurrency 4 --repeats 3 --seed 42 \
  --output artifacts/routing_comparison.json
```

This compares `least-queue`, `round-robin`, `prefix-aware`, and `online`, with
policy order randomized on each repeat. Results include per-run p50/p95/p99
streaming TTFT, successful-stream throughput, status counts, and per-policy
mean p95/throughput. Set `OPENAI_API_KEY` only if the existing replicas require
it. `--prefix-hits` supplies one fixed prefix-hit mapping for all requests, so
use it only with a workload whose prompts share that prefix state. Keep model,
replicas, prompts, concurrency, and hints fixed across comparisons. Live
repeated runs are still required for evidence; mock tests check plumbing only.

## Legacy cache-eviction experiments

Static policies (LRU/LFU, fixed thresholds) react the same way regardless of
context. An RL agent learns *when* to intervene and *which* action to take
given the full state (latency, memory, load), trading a small action cost now
against a large latency/overflow penalty later.

The project implements **two agents behind one interface** so they can be
compared head-to-head on the identical environment:

- **Tabular Q-learning** — the state space is small, so a discretized Q-table
  gives sub-millisecond, GPU-free, fully inspectable inference.
- **DQN (PyTorch)** — an MLP Q-network with experience replay and a target
  network; generalizes across states without manual discretization and reaches
  a comparable policy in fewer environment steps.

## Architecture

```
scalerl/                 importable library
  config.py              all hyperparameters as dataclasses (reproducibility)
  env.py                 ScaleRLCacheEnv — a real gymnasium.Env
  agent.py               QLearningAgent (discretized state, save/load)
  dqn.py                 DQNAgent (Q-network, replay buffer, target net)
  normalize.py           ObservationNormalizer for the neural agent
  baselines.py           ThresholdHeuristic, Idle, LRU simulator
  routing.py             least-queue, round-robin, prefix-aware, online TTFT
  vllm_proxy.py          OpenAI-compatible vLLM proxy and telemetry
  trace_benchmark.py     libCacheSim trace replay + provenance
  experiment.py          YAML -> dataclass config loader
  tracking.py            per-run params/metrics logging (+ optional MLflow)
configs/                 declarative experiment configs (qlearning.yaml, dqn.yaml)
train.py                 offline training (--algo | --config) -> artifacts + curve
evaluate.py              controlled benchmark -> artifacts/benchmark_*.{json,csv,png}
server.py                FastAPI gateway; loads the trained policy at startup
serve_vllm_router.py     proxy for existing vLLM replicas
benchmark_vllm.py        streaming TTFT/throughput load measurement
scalerl_dashboard.html   Chart.js monitoring dashboard
tests/                   pytest suite (env, agents, baselines, config)
```

The environment is a genuine `gymnasium.Env` (`reset() -> (obs, info)`,
`step() -> (obs, reward, terminated, truncated, info)`) and passes
`gymnasium.utils.env_checker.check_env`.

## MDP formulation

**State** `[latency (ms), memory utilization (%), request volume (RPS)]`

**Actions**

| ID | Action | Effect |
| -- | ------ | ------ |
| 0 | `IDLE_STANDBY` | No intervention |
| 1 | `SOFT_EVICTION` | Drop cold tier (−15% mem, small latency cost) |
| 2 | `AGGRESSIVE_EVICTION` | Drop warm+cold tiers (−35% mem, larger cost) |
| 3 | `DYNAMIC_TRAFFIC_REROUTE` | Offload 25% of traffic to a backup node |

**Reward** balances a super-linear latency penalty, a hard penalty above 90%
memory utilization, a throughput reward, and a per-action operational cost, so
the agent is discouraged from thrashing the cache or over-rerouting.

## Quickstart

```bash
pip install -r requirements.txt

python train.py --config configs/qlearning.yaml   # -> artifacts/q_table.npy
python train.py --config configs/dqn.yaml         # -> artifacts/dqn.pt
python evaluate.py                                # benchmark all policies
pytest                                            # run the test suite

python server.py                    # serve the trained policy on :8000
# open http://localhost:8000 for the dashboard
```

### Real-trace cache benchmark

The controller benchmark above uses the bundled simulator. For a separate,
trace-driven cache-policy comparison, `benchmark_traces.py` runs libCacheSim
against the traces and cache-size ratios in a JSON manifest:

```bash
python benchmark_traces.py \
  --manifest configs/cache_trace_benchmark.example.json
```

The example compares public Microsoft Cambridge block-storage traffic with a
held-out CloudPhysics VM block-storage trace, using LRU, LFU, ARC, LIRS, S3-FIFO,
GDSF, LeCaR, and oracle-only `BeladySize`. `LeCaR` is an online adaptive
learning-based baseline, not a trace-trained RL policy. Each trace is replayed
for every policy and capacity. Results include full-trace request and byte hit rates plus a
percentile-bootstrap 95% interval and interquartile range over up to 20
non-overlapping temporal windows. Each window has a warm-up prefix excluded
from its measured hit rate. The interval describes variation across those
windows; it is **not** a confidence interval for the full-trace hit rate.
The existing synthetic RL results remain separate and are not replayed on these traces.
Machine-readable output also reports percentage-point gains over LRU and the
percentage of the request/byte LRU-to-Belady oracle gap closed.
It also includes per-trace/per-capacity `policy_summaries` naming the highest
request-hit and byte-hit policies and the corresponding LRU baseline.

Output records trace/workload roles, working-set size, libCacheSim version,
manifest hash, and SHA-256 for local trace files. Remote URIs are recorded but
not content-hashed; download them locally and run the manifest against those
files when byte-for-byte trace provenance is required. `BeladySize` is
rejected for non-oracle formats because they lack future-request information.
The `heldout` label groups results only: these fixed cache baselines are not
trained on the development trace, and this runner does not evaluate the
synthetic RL policy on object-level trace requests.

These results are separate from the synthetic controller benchmark below.
Keep the RL performance claims explicitly scoped to that simulator until an
RL policy is trained and evaluated in a trace-driven task.

### Trace-driven cache RL environment

`TraceCacheEnv` provides a bounded Gymnasium environment for object-level
trace replay. It accepts a libCacheSim reader or a manifest-style trace URI,
uses a byte-bounded cache, and exposes four eviction-strategy actions:
`LRU`, `LFU`, `FIFO`, and `SIZE`. Observations contain normalized object size,
cache utilization, recent hit rate, object frequency, recency, and episode
progress. A hit rewards `+1.0` and a miss penalizes `-0.05` by default.

```python
from scalerl import TraceCacheEnv, TraceEnvConfig

env = TraceCacheEnv(
    trace_uri="s3://cache-datasets/cache_dataset_oracleGeneral/"
    "2015_cloudphysics/w105.oracleGeneral.bin.zst",
    trace_type="ORACLE_GENERAL_TRACE",
    config=TraceEnvConfig(
        cache_size_bytes=185571020,
        warmup_steps=2500,
        max_steps=25000,
    ),
)
```

Warm-up fills the cache before measured steps. Training must use development
traces only and evaluate on held-out traces; the supplied MSR/CloudPhysics
manifest makes this split explicit. This environment is separate from the
synthetic `ScaleRLCacheEnv` and does not yet contain a trained RL policy.

### Trace-trained policy prototype

`train_trace.py` trains a small tabular Q-learning policy on MSR only and
evaluates the same policy once on the held-out CloudPhysics trace:

```bash
python train_trace.py --steps 50000 --cache-size-ratio 0.10 --seed 42
```

Both traces use their own working-set bytes for the same cache-size ratio.
The output is saved as `artifacts/trace_rl_results.json` and must not be
interpreted as evidence for the synthetic controller benchmark.

Use `--algo dqn` to train the replay-buffer DQN instead of tabular Q-learning:

```bash
python train_trace.py --algo dqn --steps 50000 \
  --cache-size-ratio 0.10 --seed 42 \
  --model artifacts/trace_dqn.pt --output artifacts/trace_dqn_results.json
```

For multiple seeds, use:

```bash
python train_trace.py --steps 50000 --cache-size-ratio 0.10 --seeds 42 43 44
```

Each run reports development/held-out RL hit rates plus seed-matched LRU, LFU,
FIFO, and SIZE baselines.

**Current caveat:** the short smoke episodes are not a sufficient learned-policy
comparison. For a 10% cache, a 25k-request episode may not force enough eviction
to separate policies. Keep this prototype separate from
`trace_benchmark_results.json` until longer episodes or a smaller cache-size
configuration demonstrate policy separation.
Use `--warmup-steps`, `--episode-steps`, and `--cache-size-ratio` to stress the
prototype. The JSON diagnostics report baseline spread and set
`sufficient_policy_separation` only when development and held-out spreads reach
at least one percentage point.

Training decays epsilon after every measured step, rather than only at episode
termination, so short trace episodes do not remain permanently exploratory.
The prototype uses a 4-bin-per-feature tabular state grid to reduce sparse
state coverage; this is one policy-learning scale, not a final RL architecture.

A 10k-step, 1%/100k-request stress run is preserved at
`artifacts/trace_rl_stress_10k.json`. It reached 63.515% on MSR versus 65.156%
for LFU and 37.449% on CloudPhysics versus 37.787% for LFU. This is a negative
prototype result: do not claim RL is effective until repeated seeds show
meaningful held-out improvement over the strongest fixed baseline.
The same stress configuration with the replay-buffer DQN is preserved at
`artifacts/trace_rl_dqn_stress.json`. It reached 64.468% on MSR versus 65.156%
for LFU and 37.911% on CloudPhysics versus 37.787% for LFU. DQN improves on
the held-out LRU baseline (+0.462 percentage points) and on the tabular
prototype (+0.462 percentage points), but remains below held-out LFU. This
is a single-seed negative result and does not establish a general RL
advantage.

Runs are declarative (YAML configs) and seeded, so they reproduce exactly.
You can also drive training from the CLI:

```bash
python train.py --algo qlearning --steps 400000 --seed 42 --track
python train.py --algo dqn        --steps 200000 --seed 42 --track
python evaluate.py --episodes 300 --seed 2024
```

`--track` writes per-run hyperparameters and metrics to `runs/<timestamp>-<name>/`
(`params.json` + `metrics.jsonl`); add `--mlflow` to mirror to MLflow if installed.

## Results

Measured by `evaluate.py` over **300 episodes** (seed `2024`). The two learned
agents were trained with the configs above (Q-learning: 400k steps; DQN: 200k
steps). Every policy is evaluated on the **same** episode seeds, so differences
reflect decisions, not luck.

| Policy | Mean latency (ms) | p95 (ms) | p99 (ms) | Mean memory (%) | Overflow steps (%) | Mean episode reward |
| ------ | -----------------: | -------: | -------: | ---------------: | -----------------: | ------------------: |
| **ScaleRL — Q-learning** | **67.4** | **91.3** | **102.2** | 10.0 | 0.0 | +1211 |
| **ScaleRL — DQN** | 75.9 | 102.5 | 114.2 | 10.3 | 0.0 | **+1230** |
| Threshold heuristic | 134.0 | 181.5 | 196.9 | 53.6 | 0.0 | −69 |
| Idle (no-op) | 442.0 | 598.6 | 602.8 | 77.5 | 69.5 | −53752 |

Within this simulator only, both learned agents outperform the heuristic:
**~43–50% lower mean and p99 latency**, with **zero** memory-overflow events
(the no-op policy overflows on ~70% of steps).

![Q-learning curve](artifacts/qlearning_learning_curve.png)
![DQN learning curve](artifacts/dqn_learning_curve.png)
![Benchmark comparison](artifacts/benchmark_comparison.png)

### Tabular Q-learning vs DQN

A deliberate, controlled comparison rather than a claim that "deeper is better":

| Aspect | Tabular Q-learning | DQN |
| ------ | ------------------ | --- |
| Model | 13×11×11×4 Q-table (~6k cells) | 2-layer MLP, **4,676** params |
| Steps to converge | ~300k | **~150k** (better sample efficiency) |
| Best on this env | **lowest latency** (67.4 ms mean) | **highest reward** (+1230) |
| Inference | array lookup, no framework | tensor forward pass |
| Interpretability | full (inspect the table) | opaque |
| Manual tuning | needs good state binning | no discretization needed |

**Takeaway:** on a low-dimensional state space, tabular Q-learning is the
pragmatic choice — cheaper, faster, and inspectable — and here it even edges
out DQN on latency. DQN reaches a comparable (slightly higher-reward) policy in
roughly half the environment steps and needs no hand-designed bins, which is
what pays off as the state space grows. Having both behind one interface makes
that tradeoff concrete instead of hypothetical.

> **Caveat.** These results describe agent behavior *within this simulator*.
> The simulator's dynamics are a modeling choice, not measurements from real
> infrastructure; the fair takeaway is that the learned policies substantially
> outperform sensible baselines *on the same environment*.

## API

`POST /api/v1/inference`

```json
{ "latency": 115.4, "memory_utilization": 87.2, "request_volume": 4200.0 }
```

```json
{
  "action_id": 2,
  "action_name": "AGGRESSIVE_EVICTION",
  "recommendation": "High load warning. Triggering immediate core memory cleanup blocks.",
  "inference_ms": 0.03
}
```

`GET /api/v1/health` reports whether a trained policy is loaded and the
Q-table density. The gateway loads the tabular policy (`q_table.npy`) by
default; both agents expose the same `get_action` interface, so swapping in the
DQN checkpoint is a one-line change.

## Deployment

Multi-stage Docker build. The policy is **trained during the build**, so the
runtime image ships with a ready `artifacts/q_table.npy` and starts by loading
it (no in-process training):

```bash
docker build -t scalerl .
docker run -p 8000:8000 scalerl
```

## Testing & CI

33 `pytest` tests cover the env contracts (5-tuple API, bounds, determinism,
reward sign), the tabular agent (discretization bounds, Q-update math, epsilon
decay, save/load), the DQN agent (network shapes, replay buffer, normalizer,
optimization, save/load), the YAML config loader, and the baselines. GitHub
Actions runs lint + tests + a smoke train/eval + a Docker build on every push.

## Roadmap (future work)

- Prometheus `/metrics` endpoint feeding the dashboard live
- Double DQN / dueling heads and a sweep over env difficulty
- Multi-agent / shared-policy synchronization to make the "distributed" story real
