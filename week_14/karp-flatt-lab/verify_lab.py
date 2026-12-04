import json
import math
from pathlib import Path
from collections import defaultdict, Counter


MIN_RUNTIME = 7000

EXPECTED_COUNTS = {
    1: 24,
    2: 12,
    3: 12,
    4: 10
}


def load_logs(task):

    path = Path(f"logs/task{task}.jsonl")

    with path.open() as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def group_key(task, row):

    if task == 1:
        return row["mode"], row["N"], row["seed"]

    if task in (2, 3):
        return row["N"], row["steps"]

    return row["M"], row["scale"]


def verify_task(task, rows):

    assert len(rows) == EXPECTED_COUNTS[task], (
        f"Task {task}: incorrect trial count"
    )

    baselines = defaultdict(list)

    for r in rows:

        assert r["Tp"] > 0
        assert r["end_ns"] > r["start_ns"]
        assert r["cpu_ns"] >= 0

        measured = (
            r["end_ns"] - r["start_ns"]
        ) / 1e9

        assert math.isclose(
            measured, r["Tp"],
            rel_tol=1e-6
        )

        assert len(r["sha256"]) == 64
        int(r["sha256"], 16)

        assert r["parent"]["pid"] > 0
        assert r["workers"]

        for key in [
            "process_time_ns",
            "ru_nvcsw",
            "ru_nivcsw"
        ]:
            assert key in r["parent"]

        for w in r["workers"]:

            usage = w.get("usage", w)

            assert usage["pid"] > 0

            for key in [
                "process_time_ns",
                "ru_nvcsw",
                "ru_nivcsw"
            ]:
                assert key in usage

        if r["p"] == 1:
            baselines[group_key(task, r)].append(r)

    for r in rows:

        key = group_key(task, r)

        assert key in baselines, (
            f"Task {task}: missing baseline"
        )

        hashes = {
            b["sha256"]
            for b in baselines[key]
        }

        assert len(hashes) == 1
        assert r["sha256"] in hashes, (
            f"Task {task}: hash mismatch"
        )

    if task == 1:

        counts = Counter(
            (r["mode"], r["p"])
            for r in rows
        )

        expected = {
            (mode, p): 3
            for mode in ["threads", "processes"]
            for p in [1, 2, 4, 8]
        }

        assert counts == expected
        assert len({r["sha256"] for r in rows}) == 1

    elif task in (2, 3):

        counts = Counter(r["p"] for r in rows)

        assert counts == {
            1: 3, 2: 3, 4: 3, 8: 3
        }

        assert all(r["steps"] == 500 for r in rows)

    else:

        counts = Counter(
            (r["p"], r["mode"])
            for r in rows
        )

        expected = {(1, "static"): 4}

        for p in [4, 8]:
            for mode in ["static", "medium", "fine"]:
                expected[(p, mode)] = 1

        assert counts == expected

        for r in rows:

            p = r["p"]
            m = r["M"]

            if r["mode"] == "static":
                chunk = m // p

            elif r["mode"] == "medium":
                chunk = m // (8 * p)

            else:
                chunk = 1

            assert r["chunksize"] == max(1, chunk)

    print(
        f"Task {task}: "
        f"{len(rows)} trials, "
        f"hashes and telemetry fields PASSED"
    )

    return baselines


def print_table(all_logs, all_baselines):

    print("\nUNIFIED KARP-FLATT SUMMARY")
    print("-" * 100)

    print(
        f"{'Task':>4} "
        f"{'Mode':>15} "
        f"{'p':>3} "
        f"{'Trials':>6} "
        f"{'T1 (s)':>12} "
        f"{'Tp (s)':>12} "
        f"{'S(p)':>10} "
        f"{'E(p)':>10} "
        f"{'e(p)':>12}"
    )

    print("-" * 100)

    for task, rows in all_logs.items():

        groups = defaultdict(list)

        for r in rows:
            groups[(r["mode"], r["p"])].append(r)

        for (mode, p), group in groups.items():

            baseline = all_baselines[task][
                group_key(task, group[0])
            ]

            t1 = sum(
                r["Tp"] for r in baseline
            ) / len(baseline)

            tp = sum(
                r["Tp"] for r in group
            ) / len(group)

            speedup = t1 / tp
            efficiency = speedup / p

            if p == 1:
                metric = "N/A"

            else:
                e = (
                    p * tp - t1
                ) / (t1 * (p - 1))

                metric = f"{e:.6f}"

            print(
                f"{task:>4} "
                f"{mode:>15} "
                f"{p:>3} "
                f"{len(group):>6} "
                f"{t1:>12.2f} "
                f"{tp:>12.2f} "
                f"{speedup:>10.6f} "
                f"{efficiency:>10.6f} "
                f"{metric:>12}"
            )

    print("-" * 100)


def main():

    print("=" * 100)
    print("KARP-FLATT LAB FINAL VERIFICATION")
    print("Student: Tekebay Aidyn")
    print("Student ID: 230103250")
    print("=" * 100)

    all_logs = {}
    all_baselines = {}

    for task in range(1, 5):

        rows = load_logs(task)

        all_logs[task] = rows

        all_baselines[task] = verify_task(
            task, rows
        )

    ipc_hashes = {
        r["sha256"] for r in all_logs[2]
    }

    shm_hashes = {
        r["sha256"] for r in all_logs[3]
    }

    assert ipc_hashes == shm_hashes
    assert len(ipc_hashes) == 1

    ipc_workloads = {
        (r["N"], r["steps"])
        for r in all_logs[2]
    }

    shm_workloads = {
        (r["N"], r["steps"])
        for r in all_logs[3]
    }

    assert ipc_workloads == shm_workloads

    print("\nIPC / Shared Memory parity: PASSED")
    print("Matching hash:", next(iter(ipc_hashes)))

    print_table(all_logs, all_baselines)

    total_time = 0
    total_trials = 0

    print("\nRUNTIME AUDIT")
    print("-" * 50)

    for task, rows in all_logs.items():

        task_time = sum(
            r["Tp"] for r in rows
        )

        total_time += task_time
        total_trials += len(rows)

        print(
            f"Task {task}: "
            f"{task_time:.2f}s "
            f"({task_time / 60:.2f} min)"
        )

    print("-" * 50)

    print(f"Total trials: {total_trials}")
    print(f"Total runtime: {total_time:.2f}s")
    print(f"Total minutes: {total_time / 60:.2f}")
    print(f"Required runtime: {MIN_RUNTIME}s")

    assert total_time >= MIN_RUNTIME, (
        "Minimum runtime requirement not met"
    )

    print("Runtime requirement: PASSED")

    print("\nEXPERIMENT LIMITATIONS")
    print(
        "Task 1 used a reduced workload "
        "N=35091831 instead of the full "
        "calibrated workload."
    )
    print(
        "Task 2 used a shorter baseline "
        "than the approximately 300 seconds "
        "specified in the assignment."
    )
    print(
        "Task 3 reused the Task 2 workload "
        "to preserve numerical comparability."
    )
    print(
        "Task 4 used four baseline trials "
        "and six parallel configurations."
    )
    print(
        "The lab is stored inside the parent "
        "CSS314 Git repository."
    )
    print(
        "Verification checks recorded data, "
        "not independent telemetry authenticity "
        "or full assignment compliance."
    )

    print("\n" + "=" * 100)
    print("VERIFICATION PASSED")
    print("=" * 100)


if __name__ == "__main__":
    main()