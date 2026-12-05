<p align="center">
  <img src="assets/orion_logo.png" alt="Project Orion — Neuromorphic Wave Engine" width="420" />
</p>

<h1 align="center">Orion SDK (<code>orion-sdk</code>)</h1>
<p align="center">
  <strong>Deterministic, Event-Driven Neuromorphic Wave Engine for CPU</strong><br />
  <em>Zero GPU · Zero Backpropagation · 0% CPU in Silence · Bit-Exact Determinism · Python 3.9–3.14+</em>
</p>

<p align="center">
  <img alt="Version" src="https://img.shields.io/badge/version-0.0.1.1-2563eb" />
  <img alt="Python" src="https://img.shields.io/badge/python-3.9%20--%203.14%2B%20(abi3)-0f172a" />
  <img alt="Platform" src="https://img.shields.io/badge/platform-Windows%20x64%20%7C%20Linux%20x64%20%7C%20Linux%20ARM64-059669" />
  <img alt="License" src="https://img.shields.io/badge/license-Non--Commercial%20EULA-64748b" />
</p>

---

## What is Orion SDK?

**Orion SDK (`orion_sdk`)** is a native, CPU-only, event-driven neuromorphic runtime exposed to Python as a self-contained binary package (zero external Python dependencies, zero GPU requirements).

Unlike conventional tensor frameworks that multiply dense floating-point matrices on a fixed clock, Orion operates on **sparse, event-driven temporal signals**:
- **True Idle Sleep (`0%` CPU):** when no signals are propagating, a session immediately enters `is_idle == True` and consumes zero compute.
- **100% Bit-Exact Determinism:** pure integer core arithmetic delivers identical results across runs, platforms, and multi-threaded execution.
- **No Global Gradient / No Backpropagation:** adaptation, working memory, habituation, predictive self-modulation, multi-hop memory recall, and offline consolidation emerge locally from signal timing and phase coherence.
- **Multi-Node Scaling (`Network`):** compose multiple specialized nodes connected by delayed directional routes (`feedforward`, `feedback`, `novelty`), a central priority router, native multi-core execution (`threads`), and offline `replay()` consolidation.
- **Binary Persistence (`.orion`):** atomic save/load of learned session states (`Session.save` / `Session.from_file`) and full multi-node networks (`Network.save_bundle` / `Network.from_bundle`) with optional user keys.
- **GIL-Free Native Execution:** native calls release Python's GIL, enabling true multi-core scaling via `Network(threads=N)` or `ThreadPoolExecutor`.

---

## System Requirements

- **OS (64-bit):**
  - Windows 10/11 (`win_amd64`)
  - Linux `x86_64` (`manylinux2014_x86_64`, glibc `>= 2.17`)
  - Linux `ARM64` (`manylinux2014_aarch64`, glibc `>= 2.17` — Raspberry Pi 4/5 64-bit, NVIDIA Jetson, ARM servers)
- **Python:** `>= 3.9` (Limited API `cp39-abi3` — one wheel supports Python 3.9 through 3.14+)
- **Hardware:** Standard CPU only (no GPU, no external Python packages)

---

## Installation

Install the prebuilt wheel for your platform directly from [GitHub Releases (`v0.0.1.1`)](https://github.com/x1000z1/orion_sdk_runtime/releases/tag/v0.0.1.1):

**Windows (x64):**
```bash
pip install https://github.com/x1000z1/orion_sdk_runtime/releases/download/v0.0.1.1/orion_sdk-0.0.1.1-cp39-abi3-win_amd64.whl
```

**Linux (`x86_64`, `manylinux2014`):**
```bash
pip install https://github.com/x1000z1/orion_sdk_runtime/releases/download/v0.0.1.1/orion_sdk-0.0.1.1-cp39-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
```

**Linux ARM64 / Raspberry Pi 4 & 5 64-bit (`aarch64`, `manylinux2014`):**
```bash
pip install https://github.com/x1000z1/orion_sdk_runtime/releases/download/v0.0.1.1/orion_sdk-0.0.1.1-cp39-abi3-manylinux2014_aarch64.manylinux_2_17_aarch64.whl
```

You can also download the `.whl` packages and `SHA256SUMS.txt` manually from the [Releases page](https://github.com/x1000z1/orion_sdk_runtime/releases).

Verify installation:
```python
from orion_sdk import Session, __version__

print("Orion SDK:", __version__)
with Session() as s:
    print(s, "| channels:", s.input_channels, "->", s.output_channels)
```

---

## Quick Start

### 1. Single Session (`Session` + `Presets.reasoning()`)

```python
from orion_sdk import Session, Presets, make_pattern

with Session(lanes=30) as s:
    # Enable predictive self-modulation, multi-hop recall, hypothesis switching & feedback
    s.configure(**Presets.reasoning(reverb_phase_shift=0))

    burst = make_pattern(count=3, level=180, start=0, step=4)
    for _ in range(4):
        s.send_many([2, 3, 6, 7, 10, 11], burst, base_lane=5)
        s.run_window(steps=75)

    tel = s.telemetry()
    print(
        f"Echoes: {tel.reverb_echoes} | Resonances: {tel.reverb_resonances} | "
        f"Predictive updates: {tel.predictive_updates}"
    )

    rep = s.run_until_idle(max_steps=2500)
    print(f"Idle: {rep.is_idle} | Committed: {rep.committed_count} | Dominant ch: {rep.dominant_channel}")

    # Save binary snapshot (.orion)
    s.save("session_state.orion", key="optional-key")
```

### 2. Multi-Node Network (`Network` + Router + Offline `replay`)

```python
from orion_sdk import Network, Presets, make_pattern

with Network(nodes=3, lanes=30, threads=4) as net:
    net.configure_node(0, **Presets.memory(memory_slots=8, memory_recall=120))
    net.configure_node(1, **Presets.reasoning())
    net.configure_node(2, **Presets.biological())

    net.connect(0, 1, kind="novelty", delay=4, gain=240)
    net.connect(1, 2, kind="feedforward", delay=4, gain=240)
    net.connect(1, 0, kind="feedback", delay=20, gain=120, max_energy=30)
    net.configure_router(enabled=True, suppression=180, focus_decay=120, loop_guard=1200)

    pat = make_pattern(count=4, level=220, start=0, step=4)
    for _ in range(3):
        net.send_many(0, [2, 3, 6, 7, 10, 11], pat, base_lane=5)
        rep = net.run_until_idle(2500)

    # Offline memory consolidation from node 0 into node 2
    cons = net.replay(0, 2, cycles=3)
    print(
        f"Committed: {rep.committed} | Novelty: {rep.novelty_events} | "
        f"Replayed: {cons.replayed_entries} | Locked links: {cons.target_locked_after}"
    )

    net.save_bundle("checkpoints/orion_net", key="optional-key")
```

---

## Key Capabilities (`0.0.1.1`)

| Capability | API Entry Point | Description |
| :--- | :--- | :--- |
| **Episodic & Streaming Modes** | `step()`, `run_until_idle()`, `run_window()` | Run single event steps, settle cleanly to idle, or process continuous live streams |
| **Signal Encoding** | `send()`, `send_sequence()`, `send_many()`, `make_pattern()` | Submit timed `(delay, level)` bursts across channels and phase lanes (`0..lanes-1`) |
| **Selective Sensorimotor Core** | `Presets.sensorimotor()`, `column_focus`, `output_inhibition_*`, `output_homeostasis*` | Parallel multi-output activity islands, local Mexican-hat lateral inhibition (`O(radius)`), and lazy output threshold homeostasis (`0%` CPU in silence) |
| **Memory & Pattern Completion** | `Presets.memory()`, `memory_stats()` | Store compact temporal patterns and reconstruct responses from partial cues |
| **Working Memory & Habituation** | `Presets.working_memory()`, `Presets.habituation()` | Retain short-term context across gaps or break out of repetitive loops |
| **Biological Sparsity** | `Presets.biological()` | Prune redundant links, cap outgoing fan-out, and contract mature paths for faster CPU execution |
| **Integrated Reasoning** | `Presets.reasoning()` | Predictive self-modulation (`predictive_gain`), multi-hop recall (`recall_hops`), hypothesis switching (`hypothesis_switch`), internal feedback (`efference_gain`) |
| **Multi-Node Composition** | `Network`, `connect()`, `configure_router()`, `replay()` | Build parallel multi-node topologies with priority routing, novelty gating, and offline consolidation |
| **Binary Persistence** | `save()`, `Session.from_file()`, `save_bundle()`, `Network.from_bundle()` | Compact binary `.orion` snapshot and multi-node bundle storage |

---

## Documentation & Examples

- Practical Cookbook (encoding patterns, 7 verified recipes & pitfalls): [`COOKBOOK.md`](COOKBOOK.md)
- Full Researcher's API Reference: [`ORION_SDK_GUIDE.md`](ORION_SDK_GUIDE.md)
- Runnable scripts:
  - [`examples/quickstart.py`](examples/quickstart.py) — episodic, streaming, predictive self-modulation, and `.orion` roundtrip
  - [`examples/multi_node_network.py`](examples/multi_node_network.py) — 3-node parallel `Network`, priority router, `replay()`, and bundle persistence

---

## License & Commercial Inquiries

Orion SDK is proprietary binary software licensed **free of charge for non-commercial research, evaluation, education, and personal testing** under the terms of [`EULA.md`](EULA.md) (`LicenseRef-Proprietary`).

- **Commercial / production / industrial / SaaS use** requires a separate written commercial license.
- **Commercial licensing & collaboration inquiries:** `xzgate0421@gmail.com`

---

<p align="center">
  <sub>Created by <strong>x1000z1</strong> · Crafted in Poland 🇵🇱</sub>
</p>
