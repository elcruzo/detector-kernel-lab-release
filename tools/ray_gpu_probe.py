"""List GPU nodes in an existing Ray cluster without running a benchmark."""

import argparse
import json
import subprocess


def main():
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-identifiers", action="store_true")
    args = parser.parse_args()
    ray.init(address="auto")
    try:

        @ray.remote(num_gpus=1)
        def inspect_gpu():
            import os

            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,driver_version,memory.total",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            return {
                "cuda_visible_devices": visible
                if all(c in "0123456789," for c in visible)
                else "allocated_by_scheduler",
                "nvidia_smi": result.stdout.strip(),
            }

        nodes = [
            node
            for node in ray.nodes()
            if node["Alive"] and node["Resources"].get("GPU", 0) >= 1
        ]
        if not nodes:
            raise RuntimeError("No live GPU nodes are registered with Ray")

        for index, node in enumerate(nodes, 1):
            task = inspect_gpu.options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(
                    node["NodeID"], soft=False
                )
            ).remote()
            ready, _ = ray.wait([task], timeout=10)
            if not ready:
                ray.cancel(task)
                print(
                    json.dumps({"node": index, "status": "GPU unavailable"}),
                    flush=True,
                )
                continue
            print(
                json.dumps(
                    {
                        "node": index,
                        **(
                            {"node_id": node["NodeID"]}
                            if args.include_identifiers
                            else {}
                        ),
                        **ray.get(task),
                    },
                    indent=2,
                ),
                flush=True,
            )
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
