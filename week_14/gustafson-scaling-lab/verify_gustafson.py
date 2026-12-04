import os
import json
import math
import sys


PROCESSES = [1, 2, 4, 8]
MIN_TIME = 5700

errors = []


def read_log(task):
    path = f"logs/task{task}.jsonl"

    if not os.path.exists(path):
        errors.append(f"Missing file: {path}")
        return []

    rows = []

    with open(path) as f:
        for i, line in enumerate(f, 1):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                errors.append(f"{path}: invalid line {i}")

    return rows


def check_row(row, task):
    required = [
        "p", "Tp", "Tsetup", "Tparallel",
        "Treduce", "alpha", "Eweak",
        "Sscaled", "sha256", "parent",
        "workers", "start_ns", "end_ns",
        "work_ratio"
    ]

    for key in required:
        if key not in row:
            errors.append(f"Task {task}: missing {key}")
            return False

    p = row["p"]
    t = row["Tp"]

    if p not in PROCESSES or t <= 0:
        errors.append(f"Task {task}: invalid p or time")
        return False

    total = (
        row["Tsetup"]
        + row["Tparallel"]
        + row["Treduce"]
    )

    if not math.isclose(total, t, abs_tol=0.001):
        errors.append(f"Task {task}: timing mismatch")

    measured = (
        row["end_ns"] - row["start_ns"]
    ) / 1e9

    if not math.isclose(measured, t, abs_tol=0.001):
        errors.append(f"Task {task}: clock mismatch")

    alpha = (row["Tsetup"] + row["Treduce"]) / t

    if not math.isclose(
        alpha, row["alpha"], abs_tol=0.000001
    ):
        errors.append(f"Task {task}: alpha mismatch")

    speedup = p - alpha * (p - 1)

    if not math.isclose(
        speedup, row["Sscaled"], abs_tol=0.000001
    ):
        errors.append(f"Task {task}: speedup mismatch")

    digest = row["sha256"]

    if len(digest) != 64 or any(
        c not in "0123456789abcdef" for c in digest
    ):
        errors.append(f"Task {task}: invalid SHA256")

    metrics = [
        "pid", "ru_utime", "ru_stime",
        "ru_maxrss", "ru_nvcsw", "ru_nivcsw"
    ]

    usages = [row["parent"]]

    for worker in row["workers"]:
        usages.append(worker.get("usage", worker))

    for usage in usages:
        for key in metrics:
            if key not in usage:
                errors.append(
                    f"Task {task}: missing metric {key}"
                )

    pids = {
        w.get("usage", w).get("pid")
        for w in row["workers"]
    }

    if len(pids) != p or None in pids:
        errors.append(f"Task {task}: worker PID mismatch")

    return True


def average(rows, key):
    return sum(r[key] for r in rows) / len(rows)


def check_trials(rows, task, expected):
    for p in PROCESSES:
        group = [r for r in rows if r["p"] == p]

        if len(group) != expected:
            errors.append(
                f"Task {task}, p={p}: "
                f"expected {expected} trials, "
                f"found {len(group)}"
            )

        hashes = {r["sha256"] for r in group}

        if len(hashes) > 1:
            errors.append(
                f"Task {task}, p={p}: inconsistent hashes"
            )


def check_task4(rows):
    for p in PROCESSES:
        ipc = [
            r for r in rows
            if r["p"] == p and r.get("mode") == "ipc"
        ]

        shared = [
            r for r in rows
            if r["p"] == p and r.get("mode") == "shared"
        ]

        if len(ipc) != 1 or len(shared) != 1:
            errors.append(f"Task 4, p={p}: missing trial")
            continue

        if ipc[0]["sha256"] != shared[0]["sha256"]:
            errors.append(f"Task 4, p={p}: hash mismatch")
        else:
            print(f"Task 4, p={p}: hash match OK")


def print_table(name, rows):
    print()
    print(name)
    print("-" * 72)

    print(
        f"{'p':>3} "
        f"{'W(p)/W1':>12} "
        f"{'Tp (s)':>12} "
        f"{'Alpha':>12} "
        f"{'Eweak':>12} "
        f"{'Sscaled':>12}"
    )

    print("-" * 72)

    base = [r for r in rows if r["p"] == 1]

    if not base:
        return

    t1 = average(base, "Tp")

    for p in PROCESSES:
        group = [r for r in rows if r["p"] == p]

        if not group:
            continue

        t = average(group, "Tp")
        work = average(group, "work_ratio")
        alpha = average(group, "alpha")
        efficiency = t1 / t
        speedup = p - alpha * (p - 1)

        print(
            f"{p:>3} "
            f"{work:>12.4f} "
            f"{t:>12.2f} "
            f"{alpha:>12.6f} "
            f"{efficiency:>12.6f} "
            f"{speedup:>12.6f}"
        )

    print("-" * 72)


def main():
    print("Gustafson Weak Scaling Verification")
    print("=" * 72)

    total_time = 0.0
    total_trials = 0
    intervals = []

    for task in range(1, 5):
        rows = read_log(task)
        valid = []

        for row in rows:
            if check_row(row, task):
                valid.append(row)

                total_time += row["Tp"]
                total_trials += 1

                intervals.append((
                    row["start_ns"],
                    row["end_ns"]
                ))

        if task == 1:
            check_trials(valid, task, 3)
            print_table("Task 1 - Monte Carlo", valid)

        elif task == 2:
            check_trials(valid, task, 2)
            print_table("Task 2 - Memory Bandwidth", valid)

        elif task == 3:
            check_trials(valid, task, 2)
            print_table("Task 3 - Serial Aggregation", valid)

        else:
            check_task4(valid)

            ipc = [
                r for r in valid
                if r.get("mode") == "ipc"
            ]

            shared = [
                r for r in valid
                if r.get("mode") == "shared"
            ]

            print_table("Task 4 - IPC", ipc)
            print_table("Task 4 - SharedMemory", shared)

    intervals.sort()

    for i in range(1, len(intervals)):
        if intervals[i][0] < intervals[i - 1][1]:
            errors.append("Overlapping experiments")

    print()
    print("=" * 72)
    print("Total trials:", total_trials)
    print(f"Total time: {total_time:.2f} seconds")
    print(f"Total minutes: {total_time / 60:.2f}")
    print("Required time:", MIN_TIME, "seconds")

    if total_trials != 36:
        errors.append("Expected 36 total trials")

    if total_time < MIN_TIME:
        errors.append("Minimum execution time not reached")

    if errors:
        print()
        print("VERIFICATION FAILED")

        for error in errors:
            print("-", error)

        sys.exit(1)

    print("VERIFICATION PASSED")


if __name__ == "__main__":
    main()