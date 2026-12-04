import json
import multiprocessing as mp
from pathlib import Path
import task4_nbody_weak as task4


def main():
    path = Path("logs/task4.jsonl")
    failed_path = Path("logs/task4_failed.jsonl")

    if failed_path.exists():
        raise RuntimeError("Backup already exists")

    with path.open() as f:
        rows = [json.loads(line) for line in f]

    ipc_rows = [
        r for r in rows if r["mode"] == "ipc"
    ]

    if sorted(r["p"] for r in ipc_rows) != [1, 2, 4, 8]:
        raise RuntimeError("Missing IPC results")

    n1 = ipc_rows[0]["N1"]

    hashes = {
        r["p"]: r["sha256"] for r in ipc_rows
    }

    path.rename(failed_path)

    print("Using existing IPC results")
    print("N1:", n1, flush=True)

    baseline = None

    with path.open("w") as f:
        for r in ipc_rows:
            f.write(json.dumps(r) + "\n")

        f.flush()

        for p in [1, 2, 4, 8]:
            print(
                f"Running mode=shared, p={p}",
                flush=True
            )

            r = task4.run(p, n1, "shared")
            r["trial"] = 1

            if p == 1:
                baseline = r["Tp"]

            r["Eweak"] = baseline / r["Tp"]

            match = hashes[p] == r["sha256"]

            f.write(json.dumps(r) + "\n")
            f.flush()

            print("Particles:", r["particles"])
            print(f"Time: {r['Tp']:.2f}s")
            print(f"Alpha: {r['alpha']:.6f}")
            print(f"Eweak: {r['Eweak']:.6f}")
            print(f"Sscaled: {r['Sscaled']:.6f}")
            print("Hash:", r["sha256"])
            print("Hash match:", match, flush=True)

            if not match:
                raise RuntimeError("Hash mismatch")

    print("Task 4 completed")


if __name__ == "__main__":
    mp.set_start_method("spawn")
    main()