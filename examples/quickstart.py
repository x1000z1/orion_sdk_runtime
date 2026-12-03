"""Quickstart example for Orion SDK 0.0.1 (single Session + persistence)."""

import tempfile
from pathlib import Path

from orion_sdk import Presets, Session, __version__, make_pattern


def main() -> None:
    print(f"Orion SDK v{__version__}")

    with Session(lanes=30) as s:
        s.configure(**Presets.reasoning(reverb_phase_shift=0))
        burst = make_pattern(count=3, level=180, start=0, step=4)
        channels = [2, 3, 6, 7, 10, 11]

        # Streaming windows with automatic predictive self-modulation
        for step_idx in range(4):
            s.send_many(channels, burst, base_lane=5, stride=1)
            win = s.run_window(steps=75)
            tel = s.telemetry()
            print(
                f"Window {step_idx + 1}: pending={win.pending} | echoes={tel.reverb_echoes} "
                f"| resonances={tel.reverb_resonances} | pred_updates={tel.predictive_updates}"
            )

        end = s.run_until_idle(max_steps=2500)
        print(
            f"Settled: idle={end.is_idle} | committed={end.committed_count} "
            f"| dominant_ch={end.dominant_channel} | active_links={end.active_links}"
        )

        # Binary .orion checkpoint roundtrip
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "demo_session.orion"
            saved = s.save(ckpt, key="demo-key")
            with Session.from_file(ckpt, key="demo-key") as restored:
                print(
                    f"Restored .orion checkpoint: saved={saved}, "
                    f"active_links={restored.state().active_links}, idle={restored.is_idle}"
                )


if __name__ == "__main__":
    main()
