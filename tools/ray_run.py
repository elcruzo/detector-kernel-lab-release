"""Run a command on one allocated Ray GPU node."""

import argparse
import datetime
import json
import os
from pathlib import Path
import time
import uuid


def main():
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource", required=True, help="Exact Ray GPU resource key")
    parser.add_argument("--cwd", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quiet-marker", type=Path, required=True)
    parser.add_argument("--max-load", type=float, default=3)
    parser.add_argument(
        "--include-private-metadata",
        action="store_true",
        help="Record hostnames, command arguments and working directory",
    )
    parser.add_argument(
        "--untimed",
        action="store_true",
        help="Setup or correctness only: check existing quiet marker, without claiming a timing window",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("A subprocess command is required after --")
    ray.init(address="auto")
    nodes = [
        n
        for n in ray.nodes()
        if n["Alive"] and n["Resources"].get(args.resource, 0) > 0
    ]
    if len(nodes) != 1:
        raise RuntimeError(f"Expected one live node for resource; found {len(nodes)}")
    args.output.mkdir(parents=True, exist_ok=False)
    owner = {
        "owner": f"detector-lab:{os.getpid()}:{uuid.uuid4()}",
        "start_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    marker_text = json.dumps(owner) + "\n"

    if args.untimed:
        while args.quiet_marker.exists():
            print("Waiting for another benchmark quiet marker", flush=True)
            time.sleep(10)
    else:
        while True:
            try:
                with args.quiet_marker.open("x") as marker:
                    marker.write(marker_text)
                break
            except FileExistsError:
                print("Waiting for another benchmark quiet marker", flush=True)
                time.sleep(10)
    submitted = completed = False
    try:
        while not args.untimed and os.getloadavg()[0] >= args.max_load:
            print("Waiting for head-node load:", os.getloadavg(), flush=True)
            time.sleep(10)

        @ray.remote(num_gpus=1, num_cpus=4)
        def run(command, cwd, output, max_load, untimed, private_metadata):
            import os
            import platform
            import subprocess
            import time
            from pathlib import Path

            while not untimed and os.getloadavg()[0] >= max_load:
                time.sleep(10)

            def gpu_inventory():
                return subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=name,driver_version,memory.total",
                        "--format=csv,noheader",
                    ],
                    text=True,
                ).strip()

            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            before = {
                "load": os.getloadavg(),
                "max_load": max_load,
                "cuda_visible_devices": visible
                if all(c in "0123456789," for c in visible)
                else "allocated_by_scheduler",
                "gpu": gpu_inventory(),
                "untimed": untimed,
            }
            if private_metadata:
                before.update(hostname=platform.node(), command=command, cwd=cwd)
            Path(output, "environment.json").write_text(json.dumps(before, indent=2))
            with Path(output, "execution.log").open("w") as log:
                result = subprocess.run(
                    command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT
                )
            after = {
                "returncode": result.returncode,
                "load": os.getloadavg(),
                "gpu": gpu_inventory(),
            }
            Path(output, "completion.json").write_text(json.dumps(after, indent=2))
            return after

        reference = run.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(
                nodes[0]["NodeID"], soft=False
            )
        ).remote(
            command,
            str(args.cwd),
            str(args.output),
            args.max_load,
            args.untimed,
            args.include_private_metadata,
        )
        submitted = True
        result = ray.get(reference)
        completed = True
        print(json.dumps(result, indent=2))
        if result["returncode"]:
            raise SystemExit(result["returncode"])
    finally:
        if (
            not args.untimed
            and args.quiet_marker.exists()
            and args.quiet_marker.read_text() == marker_text
        ):
            if completed or not submitted:
                args.quiet_marker.unlink()
            else:
                print(
                    "Worker completion is uncertain; retaining quiet marker for manual recovery.",
                    flush=True,
                )


if __name__ == "__main__":
    main()
