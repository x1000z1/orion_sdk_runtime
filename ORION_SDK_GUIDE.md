# Orion SDK (Python) — Researcher's Guide (`0.0.1.1`)

Complete reference for the public Python API of **`orion_sdk` (`0.0.1.1`)**, covering mental model, presets (`Presets`), pattern generation (`make_pattern`), single-session processing (`Session`), multi-node networks (`Network`), binary persistence (`.orion` files & bundles), data structures, exceptions, and FAQ.

> **Note:** `orion_sdk` is distributed as a self-contained native CPU runtime (black-box binary). This guide documents exclusively the public Python interface needed to design, run, and evaluate experiments.

---

## 1. Mental Model in 60 Seconds

Instead of static layers, tensors, and gradient descent, `orion_sdk` operates on four simple primitives:

- **`channel`** — discrete input port (`0 .. s.input_channels - 1`) or output port (`0 .. s.output_channels - 1`). Channels represent sensors, features, or decision classes.
- **`lane` / `ev.lane`** — cyclic temporal-phase lane (`0 .. s.lanes - 1`). Separate lanes allow multiple contexts, objects, or tasks to coexist cleanly within the same session.
- **`pattern` (and `make_pattern`)** — timed sequence of `(delay, level)` pairs (both `0..255`). A single isolated pulse rarely triggers a committed output; use `make_pattern(count, level=150, *, start=0, step=3)` and `send_many(channels, pattern, base_lane=...)` to submit coherent multi-channel bursts.
- **`run_until_idle` vs `run_window`**:
  - `run_until_idle(max_steps=2000)` (**episodic mode**) — runs until the session naturally returns to sleep (`is_idle == True`, 0% CPU) or reaches `max_steps`.
  - `run_window(steps=16)` (**streaming mode**) — advances up to `steps` without forcing idle, leaving live reverberating activity (`pending > 0`) to interfere with the next incoming frame.

---

## 2. Which Preset Should I Use?

All optional subsystems start disabled by default. Unpack any preset from `Presets` into `Session.configure(**Presets.xxx())` or `Network.configure_node(idx, **Presets.xxx())`, overriding any parameter via keyword arguments:

| Goal / Scenario | Recommended Preset | Key API Methods & Outputs |
| :--- | :--- | :--- |
| Store patterns & reconstruct from partial cues | `Presets.memory()` | `memory_stats()`, `report.dominant_channel`, `report.committed_count` |
| Retain short-term context across delays | `Presets.working_memory()` | `report.dominant_lane`, `run_until_idle()` |
| Break out of repetitive choices | `Presets.habituation()` | `report.dominant_lane` shift after unrewarded repetitions |
| Reinforcement / episodic reward-punishment | `Presets.rl_modulation()` | `modulate(+delta / -delta)` (`-128..127`), `state().locked_links` |
| Live streaming & unsupervised anomaly detection | `Presets.streaming_reverb()` | `run_window(steps)`, `telemetry()` (`reverb_echoes`, `reverb_dissonances`) |
| Sparse link pruning & faster CPU execution | `Presets.biological()` | `growth_cone=True`, `max_outgoing=6`, `shortcut_max_delay=24` |
| Predictive self-learning, chained recall & hypothesis switching | `Presets.reasoning()` | `telemetry()` (`reverb_resonances`, `predictive_updates`), `memory_stats().recalled` |
| Multi-node parallel scaling & offline consolidation | `Network(nodes=N, threads=T)` | `connect()`, `configure_router()`, `replay()`, `save_bundle()` |

---

## 3. `Session` API Reference

Create a session with `Session(lanes=30)` (alias `OrionSDK`) or load an existing checkpoint with `Session.from_file(path, key=None, *, lanes=30)`. Always prefer the `with` context manager so native resources are released deterministically.

### 3.1. Properties & Lifecycle
- `s.lanes -> int` — configured number of W-lanes (`16..256`).
- `s.input_channels -> int`, `s.output_channels -> int` — available port counts (`12` and `9` in the default profile).
- `s.is_idle -> bool` — `True` when no events are pending.
- `s.closed -> bool`, `s.close() -> None` — idempotent resource release.

### 3.2. Submitting Signals
- `s.send(channel, lane=0, level=128, *, delay=0, stride=1) -> tuple[int, int, int, int]`
- `s.send_sequence(channel, pattern, *, base_lane=0, stride=1) -> int`
- `s.send_many(channels, pattern, *, base_lane=0, stride=1) -> int`
- `s.send_feedback(channel, lane=0, level=64, *, stride=1) -> tuple[int, int, int, int]`
- `s.send_disruption(channel, pattern, *, base_lane=0, stride=1) -> int`

### 3.3. Processing & Control
- `s.step() -> StepReport | None` — advance one event step (`None` if idle).
- `s.run_until_idle(max_steps=2000) -> RunReport` — process until idle or limit.
- `s.run_window(steps=16) -> RunReport` — streaming window without forcing idle.
- `s.modulate(delta: int) -> int` — strengthen (`delta > 0`) or weaken (`delta < 0`) recently active links (`-128..127`).
- `s.compact() -> tuple[int, int]` — reclaim inactive entries `(reclaimed_nodes, reclaimed_links)`.
- `s.clear_pending() -> int` — immediately clear pending signals and return to idle.
- `s.state() -> StateSummary`, `s.memory_stats() -> MemoryStats`, `s.telemetry() -> WaveTelemetry`.

### 3.4. `Session.configure(...)` Parameters

All 39 keyword parameters are optional (`None` leaves the current value unchanged):

- **Execution & Exploration:** `step_guard` (`0..u32`, safety damping horizon), `lane_mixing` (`bool`), `noise` (`0..255`, deterministic jitter), `hold_cycles` (`0..u16`).
- **Modulation (`modulate`):** `modulation_gain`, `modulation_decay`, `modulation_retain` (`0..255`).
- **Session Memory:** `memory_slots` (`0..255`, `0` = off), `memory_merge` (`0..255`), `memory_recall` (`0..255`).
- **Working Memory & Habituation:** `working_gain`, `working_decay`, `habituation_gain`, `habituation_decay` (`0..255`).
- **Local E/I Balance:** `inhibitory_ratio`, `overload_density`, `min_absorption`, `max_absorption`, `reflection_delay` (`1..255`), `brake_gain`, `lateral_brake`.
- **Reverberation Loop:** `reverb_coupling` (`0..255`, `0` = off), `reverb_delay` (`1..255`), `reverb_phase_shift`, `reverb_min_energy`, `reverb_decay_steps`, `reverb_dissonance_brake` (`0..255`).
- **Biological Sparsity:** `growth_cone` (`bool`), `max_outgoing` (`0..255`, `0` = unlimited), `shortcut_max_delay` (`0..255`, `0` = off).
- **Integrated Reasoning:**
  - `predictive_gain` (`0..127`, `0` = off) — automatic predictive self-modulation (`+gain` on resonance, `-gain` on dissonance).
  - `recall_hops` (`1..8`, default `1`) — maximum chained recall hops (`A -> B -> C`) per episode when memory and reverberation are enabled.
  - `hypothesis_switch` (`0..255`, `0` = off) — speed of abandoning an unconfirmed hypothesis under sustained dissonance.
  - `efference_gain` (`0..255`, `0` = off) — internal feedback echo emitted automatically when an output channel commits (`committed == True`).
- **Sensorimotor Selectivity (`Presets.sensorimotor()`):**
  - `column_focus` (`0..255`, `0` = off) — `O(1)` directional propagation focus keeping disjoint input bands separated into parallel output islands (`255` = strict parallel bands).
  - `output_inhibition_radius` (`0..255`, `0` = global reset) — local Mexican-hat lateral inhibition radius on the output boundary (`O(radius)` per trigger, preserving distant parallel output islands).
  - `output_inhibition_gain` (`0..255`, `0` = off) — suppression subtracted from neighboring output channels within `1..=output_inhibition_radius`.
  - `output_homeostasis` (`0..255`, `0` = off) — per-channel threshold boost after each commit to prevent single-channel lock-in in RL/exploration (keep `0` for tonic outputs).
  - `output_homeostasis_decay` (`0..255`, `0` = off) — lazy decay rate returning boosted output thresholds to baseline during silence (`0%` CPU).

> **Multi-threading tip:** Native `Session` calls release Python's GIL, so independent sessions scale cleanly across CPU cores with `concurrent.futures.ThreadPoolExecutor`.

---

## 4. Multi-Node `Network` API Reference

`Network(nodes=3, *, lanes=30, threads=1)` composes multiple specialized nodes connected by delayed directional routes with native multi-core execution (`threads > 1`), zero CPU work for sleeping nodes, and 100% bit-exact determinism regardless of thread count.

- **`net.configure_node(node, **kwargs)`** — accepts the exact same keyword parameters and `Presets.*()` as `Session.configure(...)`.
- **`net.connect(src, dst, *, kind="feedforward", delay=4, gain=240, lane_shift=0, channel_offset=2, fanout=4, max_energy=0) -> bool`**:
  - `kind="feedforward"` — routes committed output events from `src` to `dst`.
  - `kind="feedback"` — safe subthreshold top-down contextual feedback (`delay >= 18`, `max_energy <= 35`, `fanout=1`).
  - `kind="novelty"` — selective bottom-up routing that attenuates expected background matching top-down context and forwards novel events at full gain.
- **`net.configure_router(*, enabled=True, suppression=180, focus_decay=64, phase_window=4, loop_guard=0, threads=None)`** — central inter-node priority router (biased competition with automatic focus decay so weaker streams are never starved).
- **`net.set_focus(node, lane, strength=240)`** — explicitly bias router priority toward a node and W-lane.
- **`net.send(node, ...)` / `net.send_many(node, ...)` / `net.modulate_node(node, delta)`**
- **`net.node_state(node)` / `net.node_memory_stats(node)` / `net.node_telemetry(node)`**
- **`net.run_until_idle(max_steps=2000) -> NetworkReport`** / **`net.run_window(steps=64) -> NetworkReport`**
- **`net.replay(src_node, dst_node, *, cycles=3, max_steps=2000) -> ReplayReport`** — offline memory consolidation transferring stored patterns from `src_node` into durable links in `dst_node`.
- **`net.save_bundle(directory, key=None) -> int`** & **`Network.from_bundle(directory, key=None) -> Network`** — saves every node as a binary `.orion` file plus a neutral `network.json` topology manifest.

---

## 5. Binary Persistence (`.orion`)

- `s.save(path, key=None) -> int` — atomically saves learned long-term state, memory entries, reverberation, biological sparsity, and reasoning parameters into a binary `.orion` file (appending `.orion` automatically if omitted).
- `s.load(path, key=None) -> StateSummary` / `Session.from_file(path, key=None, *, lanes=30) -> Session` — validates format, key match, and session compatibility before atomically restoring state. Failed loads raise `OrionStorageError` without altering the current session.

---

## 6. Data Structures & Exceptions

All report types are immutable `@dataclass(frozen=True)` objects:

- **`StateSummary`:** `cycle`, `tick`, `is_idle`, `active_nodes`, `active_links`, `locked_links`, `input_channels`, `output_channels`.
- **`MemoryStats`:** `count`, `created`, `merged`, `recalled`, `evicted`.
- **`WaveTelemetry`:** `pending`, `active_nodes`, `max_density`, `mean_density`, `inhibitory_nodes`, `mean_absorption`, `steps_since_input`, `reverb_echoes`, `reverb_dissonances`, `reverb_resonances`, `predictive_updates`.
- **`OutputEvent`:** `channel`, `lane`, `coord`, `cycle`, `tick`, `level`, `committed`, `value`.
- **`RunReport` / `StepReport`:** `steps`, `processed`, `triggered`, `dampened`, `gate_passed`, `gate_dropped`, `is_idle`, `pending`, `events`, plus helpers `any_committed`, `committed_count`, `committed_events`, `committed_channels`, `committed_lanes`, `dominant_channel`, `dominant_lane`.
- **`NetworkReport`:** `steps`, `active_node_steps`, `routed_dispatched`, `routed_delivered`, `processed`, `committed`, `novelty_events`, `feedback_delivered`, `router_suppressed`, `is_idle`, `events`, `committed_for(node)`.
- **`ReplayReport`:** `cycles`, `replayed_entries`, `target_locked_before`, `target_locked_after`, `target_links_after`, `is_idle`.
- **Exceptions:** `OrionError(RuntimeError)`, `OrionClosedError(OrionError)`, `OrionStorageError(OrionError)`, plus standard Python `TypeError` / `ValueError`.

---

## 7. Frequently Asked Questions

- **Why doesn't a single `s.send(0, lane=5, level=120)` commit an output?**
  Isolated single pulses are filtered as noise. Submit coherent bursts with `make_pattern(...)` and `send_many([2, 3, 6, 7, 10, 11], pattern, base_lane=5)`.
- **Why is `memory_stats().recalled == 0` even after entries were created?**
  Pattern completion triggers only when a weak partial cue does **not** pass the gate directly (`gate_passed == 0`), contains at least **2 `(channel, lane)` cue points** (e.g., `level=12..25`), and the stored memory was consolidated via repetition (`merged > 0`) or `modulate(+40)`. For multi-hop chaining (`recall_hops > 1`), train `A -> B` in streaming windows (`run_window`) so `A`'s echo binds to `B`.
- **Does `threads > 1` in `Network` affect determinism?**
  No — `threads=1` and `threads=4` produce bit-identical results.
