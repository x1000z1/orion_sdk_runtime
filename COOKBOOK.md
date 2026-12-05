# Orion SDK — Practical Cookbook (`0.0.1.1`)

Hands-on guide to using **`orion_sdk`** effectively: how to think about signals, how to encode your own data, which preset fits which task, verified copy-paste recipes, and the most common pitfalls to avoid.

For full class/parameter signatures, see [`ORION_SDK_GUIDE.md`](ORION_SDK_GUIDE.md).

---

## 1. Mental Model in 60 Seconds

Orion does not take dense floating-point vectors. It processes **sparse, timed event bursts**:

- **`channel` (`0..input_channels - 1`, default `0..11`):** spatial identity of a feature or sensor. Distinct patterns should use **disjoint or clearly separated channel sets**.
- **`lane` (`0..lanes - 1`, default `0..29`):** phase / temporal context slot. Useful for separating concurrent streams, temporal phases, or routing focus.
- **`level` (`0..255`):** signal energy.
  - Strong training bursts: typically `160–220`.
  - Weak partial cues for associative memory recall: typically `12–25`.
- **`delay` (`0..255`) & `make_pattern(count, level, start, step)`:** timing of spikes within a burst.
- **Why a single `s.send(0, lane=5, level=120)` produces 0 outputs:** isolated single pulses are filtered as noise. Coherent multi-channel bursts (`send_many(...)` + `make_pattern(...)`) drive propagation and learning.
- **Idle sleep (`0%` CPU):** once `run_until_idle()` finishes (`is_idle == True`), nothing runs in the background.

### Signal & Lifecycle Flow

```mermaid
flowchart LR
    IN["Input Burst<br/>send_many() + make_pattern()<br/>(channel, lane, level)"]
    RUN["Event-Driven Core<br/>run_until_idle() / run_window()"]
    OUT["Output Decoding<br/>dominant_channel / recalled /<br/>novelty_events"]
    MOD["Local Feedback<br/>modulate(+/-) or<br/>predictive_updates"]
    IDLE["Idle Sleep<br/>is_idle == True (0% CPU)"]
    SAVE["Binary Snapshot<br/>save() / Session.from_file()<br/>(.orion)"]

    IN --> RUN
    RUN --> OUT
    OUT -->|"reward / punishment"| MOD
    MOD --> RUN
    RUN -->|"queue drained"| IDLE
    IDLE -.->|"checkpoint"| SAVE
```

### Classical ML → Orion Mental Translator

| Classical ML (`PyTorch` / `sklearn`) | Orion SDK (`orion_sdk`) |
| :--- | :--- |
| `model.fit(X, y)` | Repeated `send_many(...)` + `run_until_idle()` + `modulate(+delta)` |
| `model.predict(X)` | Reload clean checkpoint (`Session.from_file(...)`) + probe + read `dominant_channel` / `recalled` |
| Loss & backpropagation | Local `modulate(+/-delta)` or automatic `predictive_updates` |
| Forward pass | Event-driven wave propagation (`run_until_idle()` or `run_window(steps)`) |
| Epoch / batch | Episode (`run_until_idle()`) or streaming frame (`run_window()`) |
| Model checkpoint (`.pt`) | Binary `.orion` file (`save()` / `save_bundle()`) |

---

## 2. Task → Right Tool (and When *Not* to Use Orion)

| Goal | Recommended Mechanism | Key Detail |
| :--- | :--- | :--- |
| **Parallel multi-output islands / sensorimotor RL** | `Presets.sensorimotor()` | Columnar focus (`column_focus`), local Mexican-hat inhibition (`output_inhibition_*`), and lazy output homeostasis (`output_homeostasis*`) |
| **Pattern completion / noise-tolerant recall** | `Presets.memory()` + `modulate(+40)` | Train strong bursts, consolidate with `modulate(+40)`, probe with weak 2-channel cues (`level=12–25`) |
| **Multi-node novelty gating** | `Network` + `kind="novelty"` + `kind="feedback"` | Top-down feedback suppresses expected background; novel events pass at full gain |
| **Offline knowledge transfer** | `Network.replay(src, dst)` | Consolidates stored entries from `src` into durable locked links in `dst` |
| **Online reward / punishment learning** | `Presets.rl_modulation()` + `modulate(+/-)` | Positive delta locks recent pathways; negative delta weakens them (no backprop) |
| **Short-term context vs repetition suppression** | `Presets.working_memory()` / `Presets.habituation()` | Working memory sustains responses across repeats; habituation dampens repeated stimuli |
| **Continuous live streams** | `run_window(steps=...)` + `Presets.reasoning(reverb_phase_shift=0)` | Keeps reverberation active across windows and triggers automatic `predictive_updates` |
| **Multi-core CPU scaling** | `Network(threads=N)` or `ThreadPoolExecutor` | Native calls release Python's GIL and stay bit-exact deterministic |

### When *Not* to Use Orion
- **Simple scalar thresholds** (e.g. *"alert if CPU > 80%"*): a plain `if` statement or z-score is simpler and more accurate.
- **Using associative memory as a single-feature anomaly detector:** associative memory is designed for **pattern completion**. If 3 out of 4 features match a stored pattern, memory will intentionally complete it as *known*. For novelty detection, use `Network` with `kind="novelty"` or separate channel groups rather than weak-cue recall.

---

## 3. Input Encoding Cheat Sheet

1. **Discrete categories / symbols:** assign each symbol a **disjoint group of input channels** (e.g. Pattern A → `[2, 3, 6, 7]`, Pattern B → `[0, 1, 4, 5]`, Pattern C → `[8, 9, 10, 11]`), and submit a coherent burst via `make_pattern(count=3..4, level=180..220, start=0, step=4)`.
2. **Temporal sequences:** encode order using `delay` offsets in `[(delay, level), ...]` or across consecutive `run_window(steps=...)` frames.
3. **Multi-stream / phase separation:** assign each stream its own `base_lane` (e.g. `4`, `12`, `20`) and use `stride=0` when you want a pattern tightly focused on one lane, or `stride=1` for phase-sweeping bursts.
4. **Clean, independent evaluation (important!):** probing a session updates its live state. To evaluate multiple probes independently without cross-contamination, **save the trained state once with `s.save("model.orion")` and load a fresh copy per probe via `Session.from_file("model.orion")`** (see Recipe 1 and Recipe 3).

---

## 4. Output Decoding Cheat Sheet

Orion returns structured event reports (`RunReport`, `StepReport`, `NetworkReport`) and counters (`WaveTelemetry`, `MemoryStats`, `StateSummary`) instead of probability vectors. Map them to decisions as follows:

| Question | What to Read |
| :--- | :--- |
| **Was a stored pattern recognized / completed?** | `rep.any_committed` **and** `s.memory_stats().recalled` increased |
| **Which discrete action / class won?** | `rep.dominant_channel` (`0..8`) or `rep.dominant_lane` (`0..lanes - 1`) |
| **Is a stream expected or novel?** | `Network`: `rep.novelty_events` & `rep.feedback_delivered`; `Session`: `tel.reverb_resonances` vs `tel.reverb_dissonances` |
| **Did learning / consolidation take effect?** | `s.state().locked_links` (grows after positive `modulate()` or `replay()`) |

### Closed-Loop Agent Pattern (Observe → Act → Modulate)

```python
from orion_sdk import Session, Presets, make_pattern

with Session(lanes=30) as s:
    s.configure(**Presets.rl_modulation())

    for step in range(50):
        # 1. Encode current observation into disjoint input channels + burst
        obs_channels = encode_observation(env.state)   # e.g. [2, 3, 6, 7]
        burst = make_pattern(count=3, level=180, start=0, step=4)
        s.send_many(obs_channels, burst, base_lane=4, stride=1)

        # 2. Propagate until idle and decode winning output channel as action
        rep = s.run_until_idle(max_steps=1500)
        action = rep.dominant_channel if rep.any_committed else default_action

        # 3. Apply environment feedback locally (+reward / -punishment)
        reward = env.step(action)          # map to integer in [-128, 127]
        if reward != 0:
            s.modulate(reward)
```

---

## 5. Verified Recipes (`orion-sdk 0.0.1.1`)

All snippets below are self-contained and verified against `orion-sdk 0.0.1.1`.

### Recipe 0: Parallel Multi-Output Islands (`column_focus` + Mexican-Hat)

Two independent input bands (`[0, 1, 2, 3]` and `[8, 9, 10, 11]`) drive two independent output islands in parallel without flooding the middle channels:

```python
from orion_sdk import Session, make_pattern

pat = make_pattern(count=4, level=220, start=0, step=4)
in_a = [0, 1, 2, 3]
in_b = [8, 9, 10, 11]

def probe(chs: list[int]) -> list[int]:
    with Session(lanes=30) as s:
        s.configure(
            column_focus=255,
            output_inhibition_radius=1,
            output_inhibition_gain=90,
        )
        bands = [0, 0, 0]
        for _ in range(3):
            s.send_many(chs, pat, base_lane=5, stride=1)
            rep = s.run_until_idle(max_steps=1500)
            for ev in rep.committed_events:
                bands[ev.channel // 3] += 1
        return bands

print("A    :", probe(in_a))        # [10, 0, 0]
print("B    :", probe(in_b))        # [0, 0, 11]
print("A + B:", probe(in_a + in_b)) # [12, 0, 11]
```

---

### Recipe 1: Associative Memory & Pattern Completion

Train a coherent pattern on channels `[2, 3, 6, 7, 10, 11]` with `modulate(+40)`, save a clean checkpoint, then probe with a weak 2-channel cue (`level=16`) that is far too weak to fire on its own.

```python
import tempfile
from pathlib import Path
from orion_sdk import Session, Presets, make_pattern

with Session(lanes=30) as s:
    s.configure(**Presets.memory(memory_slots=16, memory_recall=120))
    pattern = make_pattern(count=4, level=180, start=0, step=4)
    channels = [2, 3, 6, 7, 10, 11]

    # Train and consolidate
    for _ in range(5):
        s.send_many(channels, pattern, base_lane=5, stride=0)
        s.run_until_idle(max_steps=1500)
        s.modulate(+40)

    # Save once, then evaluate each probe on a clean copy
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "mem.orion"
        s.save(ckpt)

        # Weak partial cue on trained channels -> triggers recall
        with Session.from_file(ckpt) as p_known:
            p_known.send(2, lane=5, level=16)
            p_known.send(6, lane=5, level=16)
            r_known = p_known.run_until_idle(max_steps=1500)
            m_known = p_known.memory_stats()

        # Identical weak cue on untrained channels [0, 1] -> silent
        with Session.from_file(ckpt) as p_unknown:
            p_unknown.send(0, lane=5, level=16)
            p_unknown.send(1, lane=5, level=16)
            r_unknown = p_unknown.run_until_idle(max_steps=1500)
            m_unknown = p_unknown.memory_stats()

        print(f"Known cue  : committed={r_known.committed_count}, recalled={m_known.recalled}")
        print(f"Unknown cue: committed={r_unknown.committed_count}, recalled={m_unknown.recalled}")
```

Expected output (`0.0.1`):
```text
Known cue  : committed=12, recalled=1
Unknown cue: committed=0, recalled=0
```

---

### Recipe 2: Multi-Node Novelty Gating (`Network`)

Connect a memory node (`0`) to a reasoning node (`1`) via a `novelty` route with top-down `feedback`, and forward consolidated output to node `2`.

```python
from orion_sdk import Network, Presets, make_pattern

channels = [2, 3, 6, 7, 10, 11]
pat = make_pattern(count=4, level=220, start=0, step=4)

with Network(nodes=3, lanes=30, threads=2) as net:
    net.configure_node(0, **Presets.memory(memory_slots=8, memory_recall=120))
    net.configure_node(1, **Presets.reasoning())

    net.connect(0, 1, kind="novelty", delay=4, gain=240)
    net.connect(1, 0, kind="feedback", delay=20, gain=120, max_energy=30)
    net.connect(1, 2, kind="feedforward", delay=4, gain=240)
    net.configure_router(
        enabled=True, suppression=180, focus_decay=120, phase_window=3, loop_guard=1200
    )
    net.set_focus(0, lane=5, strength=240)

    for i in range(3):
        net.send_many(0, channels, pat, base_lane=5, stride=1)
        rep = net.run_until_idle(max_steps=2500)
        print(
            f"Round {i + 1}: committed={rep.committed}, novelty={rep.novelty_events}, "
            f"feedback={rep.feedback_delivered}, routed={rep.routed_delivered}"
        )
```

Expected output (`0.0.1`):
```text
Round 1: committed=0, novelty=0, feedback=0, routed=0
Round 2: committed=0, novelty=0, feedback=0, routed=0
Round 3: committed=99, novelty=22, feedback=3, routed=267
```

---

### Recipe 3: Clean Selective Offline Consolidation (`replay()`)

Train node `0` exclusively on pattern `A` (`[0, 1, 2, 3]`) with `column_focus=255`, transfer via `net.replay(0, 2, cycles=5)`, save a bundle, and probe clean restored copies with weak cues (`level=16`) for trained `A` vs unseen `B` (`[8, 9, 10, 11]`).

```python
import tempfile
from pathlib import Path
from orion_sdk import Network, Presets, make_pattern

pat = make_pattern(count=4, level=210, start=0, step=4)
in_a = [0, 1, 2, 3]

with Network(nodes=3, lanes=30, threads=1) as net:
    net.configure_node(0, **Presets.memory(memory_slots=8, memory_recall=120), column_focus=255)
    net.configure_node(2, **Presets.memory(memory_slots=8, memory_recall=120), column_focus=255)

    for _ in range(5):
        net.send_many(0, in_a, pat, base_lane=5, stride=0)
        net.run_until_idle(max_steps=1500)
        net.modulate_node(0, +40)

    cons = net.replay(0, 2, cycles=5, max_steps=2000)
    net.modulate_node(2, +40)

    with tempfile.TemporaryDirectory() as tmp:
        bdir = Path(tmp) / "replay_bundle"
        net.save_bundle(bdir)

        with Network.from_bundle(bdir) as n_a:
            n_a.send(2, 0, lane=5, level=16)
            n_a.send(2, 2, lane=5, level=16)
            evs_a = n_a.run_until_idle(max_steps=1500).committed_for(2)

        with Network.from_bundle(bdir) as n_b:
            n_b.send(2, 8, lane=5, level=16)
            n_b.send(2, 10, lane=5, level=16)
            evs_b = n_b.run_until_idle(max_steps=1500).committed_for(2)

print("Locked in node 2:", cons.target_locked_after)
print("Probe A (trained):", [sum(1 for e in evs_a if e.channel // 3 == i) for i in range(3)])
print("Probe B (unseen) :", [sum(1 for e in evs_b if e.channel // 3 == i) for i in range(3)])
```

Expected output (`0.0.1.1`):
```text
Locked in node 2: 470
Probe A (trained): [6, 0, 0]
Probe B (unseen) : [0, 0, 0]
```

---

### Recipe 4: Reward vs Punishment Modulation (`modulate`)

Demonstrate local reinforcement without backpropagation: positive `modulate(+60)` locks active pathways; negative `modulate(-60)` prevents consolidation.

```python
from orion_sdk import Session, Presets, make_pattern

channels = [2, 3, 6, 7, 10, 11]
pat = make_pattern(count=3, level=180, start=0, step=4)

def run_policy(delta: int) -> tuple[int, int]:
    with Session(lanes=30) as s:
        s.configure(**Presets.rl_modulation())
        for _ in range(5):
            s.send_many(channels, pat, base_lane=4, stride=1)
            s.run_until_idle(max_steps=1500)
            s.modulate(delta)
        st = s.state()
        return st.active_links, st.locked_links

print("Reward (+60)    :", run_policy(+60))
print("Punishment (-60):", run_policy(-60))
```

Expected output (`0.0.1`):
```text
Reward (+60)    : (64201, 23409)
Punishment (-60): (55885, 0)
```

---

### Recipe 5: Working Memory vs Habituation

Compare sustained responsiveness (`Presets.working_memory()`) against repetition suppression (`Presets.habituation()`) on the exact same repeated burst.

```python
from orion_sdk import Session, Presets, make_pattern

channels = [2, 3, 6, 7, 10, 11]
pat = make_pattern(count=3, level=180, start=0, step=4)

for name, preset in [
    ("working_memory", Presets.working_memory()),
    ("habituation", Presets.habituation()),
]:
    with Session(lanes=30) as s:
        s.configure(**preset)
        counts = []
        for _ in range(5):
            s.send_many(channels, pat, base_lane=6, stride=1)
            counts.append(s.run_until_idle(max_steps=1500).committed_count)
        print(f"{name:14s}: {counts}")
```

Expected output (`0.0.1`):
```text
working_memory: [0, 10, 25, 29, 29]
habituation   : [0, 9, 13, 10, 9]
```

---

### Recipe 6: Continuous Streaming & Predictive Self-Modulation

Use `run_window(steps=...)` instead of `run_until_idle()` to keep phase reverberation alive across frames and drive automatic `predictive_updates` without calling `modulate()`.

```python
from orion_sdk import Session, Presets, make_pattern

channels = [2, 3, 6, 7, 10, 11]
burst = make_pattern(count=3, level=180, start=0, step=4)

with Session(lanes=30) as s:
    s.configure(**Presets.reasoning(reverb_phase_shift=0))
    for w in range(4):
        s.send_many(channels, burst, base_lane=5, stride=1)
        rep = s.run_window(steps=75)
        tel = s.telemetry()
        print(
            f"Window {w + 1}: pending={rep.pending}, echoes={tel.reverb_echoes}, "
            f"resonances={tel.reverb_resonances}, pred_updates={tel.predictive_updates}"
        )
```

Expected output (`0.0.1`):
```text
Window 1: pending=0, echoes=0, resonances=0, pred_updates=0
Window 2: pending=1086, echoes=0, resonances=0, pred_updates=0
Window 3: pending=1201, echoes=15, resonances=161, pred_updates=217301
Window 4: pending=1195, echoes=27, resonances=301, pred_updates=389428
```

---

### Recipe 7: GIL-Free Multi-Core Scaling (`ThreadPoolExecutor`)

Each `Session` releases Python's GIL during native calls, allowing independent sessions (e.g. one per sensor or stream) to run in parallel across CPU cores with bit-exact determinism.

```python
import concurrent.futures
from orion_sdk import Session, Presets, make_pattern

channels = [2, 3, 6, 7, 10, 11]
burst = make_pattern(count=3, level=180, start=0, step=4)

def worker(lane: int) -> tuple[int, int, int]:
    with Session(lanes=30) as s:
        s.configure(**Presets.reasoning(reverb_phase_shift=0))
        for _ in range(3):
            s.send_many(channels, burst, base_lane=lane, stride=1)
            s.run_window(steps=60)
        rep = s.run_until_idle(max_steps=2000)
        return lane, rep.committed_count, rep.active_links

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    for lane, comm, links in pool.map(worker, [4, 8, 12, 16]):
        print(f"Worker lane={lane:2d}: committed={comm}, active_links={links}")
```

Expected output (`0.0.1`):
```text
Worker lane= 4: committed=7, active_links=61803
Worker lane= 8: committed=7, active_links=61803
Worker lane=12: committed=7, active_links=61803
Worker lane=16: committed=7, active_links=61803
```

---

## 6. Common Pitfalls & Quick Diagnostics

1. **`memory_stats().recalled == 0` after training:**
   - Call `s.modulate(+40)` after each training burst so entries consolidate.
   - Probe with a **weak partial cue** (e.g. 2 channels at `level=12–25`). Strong bursts fire directly without needing memory recall.
2. **Sequential probes affect each other:**
   - Probing updates live session state. For clean A/B comparisons, save a checkpoint with `s.save(...)` and reload via `Session.from_file(...)` for each probe.
3. **No output from a single `send()`:**
   - Single isolated pulses are intentionally treated as noise. Use `make_pattern(...)` + `send_many(...)`.
4. **Saturated target node in `replay()`:**
   - When measuring knowledge transfer into a target node, keep the target node unconfigured (or tuned conservatively) before `replay()` so baseline responses stay quiet and the post-replay contrast is clear.
5. **Using `run_until_idle()` in streaming tasks:**
   - `run_until_idle()` drains all activity to zero. For continuous streams where echoes should bridge consecutive frames, use `run_window(steps=...)` instead.
6. **Practical tips for long runs & RL:**
   - **Combine presets:** every preset returns a plain `dict`, e.g. `s.configure(**Presets.sensorimotor(), **Presets.biological())`.
   - **Long sessions:** enable `Presets.biological()` and call `s.compact()` periodically to reclaim dormant memory.
   - **Fast episode reset in RL:** call `s.clear_pending()` to return immediately to `is_idle == True` without losing learned links.

### Quick Diagnostics

| Symptom | Likely Cause & Fix |
| :--- | :--- |
| `committed_count == 0` | Stimulus too weak or single-channel → use `make_pattern(...)` + `send_many(...)` with `level=160–220` |
| `recalled == 0` | Missing `modulate(+40)` after training, or probe `level` too high (use `12–25`) |
| `reverb_echoes == 0` | Called `run_until_idle()` instead of `run_window()`, or streaming preset not enabled |
| `is_idle == False` after `run_until_idle()` | Increase `max_steps`, or set `loop_guard` in `Network.configure_router()` |
| Same output for different inputs | Overlapping input channels or saturated node → use disjoint channel groups and lower `level` |
