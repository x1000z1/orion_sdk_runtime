"""Multi-node parallel Network example for Orion SDK 0.0.1 (router + replay + bundle)."""

import tempfile
from pathlib import Path

from orion_sdk import Network, Presets, make_pattern


def main() -> None:
    channels = [2, 3, 6, 7, 10, 11]
    pat = make_pattern(count=4, level=220, start=0, step=4)

    with Network(nodes=3, lanes=30, threads=4) as net:
        net.configure_node(0, **Presets.memory(memory_slots=8, memory_recall=120))
        net.configure_node(1, **Presets.reasoning())
        net.configure_node(2, **Presets.biological())

        net.connect(0, 1, kind="novelty", delay=4, gain=240)
        net.connect(1, 2, kind="feedforward", delay=4, gain=240)
        net.connect(1, 0, kind="feedback", delay=20, gain=120, max_energy=30)
        net.configure_router(
            enabled=True,
            suppression=180,
            focus_decay=120,
            phase_window=3,
            loop_guard=1200,
        )
        net.set_focus(0, lane=5, strength=240)

        for round_idx in range(3):
            net.send_many(0, channels, pat, base_lane=5, stride=1)
            rep = net.run_until_idle(max_steps=2500)
            print(
                f"Round {round_idx + 1}: steps={rep.steps} | committed={rep.committed} "
                f"| routed={rep.routed_delivered} | novelty={rep.novelty_events} "
                f"| feedback={rep.feedback_delivered} | idle={rep.is_idle}"
            )

        # Offline consolidation from node 0 into node 2
        cons = net.replay(0, 2, cycles=3, max_steps=2000)
        print(
            f"Replay: entries={cons.replayed_entries} | locked_before={cons.target_locked_before} "
            f"| locked_after={cons.target_locked_after} | idle={cons.is_idle}"
        )

        # Save & restore multi-node bundle
        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / "orion_network_bundle"
            total_links = net.save_bundle(bundle_dir, key="bundle-key")
            with Network.from_bundle(bundle_dir, key="bundle-key") as restored:
                restored_links = sum(
                    restored.node_state(i).active_links for i in range(restored.nodes)
                )
                print(
                    f"Restored bundle: nodes={restored.nodes} | "
                    f"saved_links={total_links} | restored_links={restored_links}"
                )


if __name__ == "__main__":
    main()
