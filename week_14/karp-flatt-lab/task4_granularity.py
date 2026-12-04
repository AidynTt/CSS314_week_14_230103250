import os
import time
import json
import hashlib
import resource
import multiprocessing as mp


M = 16384
TARGET = 240


def get_usage():
    r = resource.getrusage(resource.RUSAGE_SELF)

    return {
        "pid": os.getpid(),
        "process_time_ns": time.process_time_ns(),
        "ru_utime": r.ru_utime,
        "ru_stime": r.ru_stime,
        "ru_maxrss": r.ru_maxrss,
        "ru_nvcsw": r.ru_nvcsw,
        "ru_nivcsw": r.ru_nivcsw
    }


def worker(args):

    index, scale = args

    t0 = time.perf_counter_ns()
    cpu0 = time.process_time_ns()

    weight = 1 + int(
        63 * (index / max(1, M - 1)) ** 8
    )

    repetitions = scale * weight

    total = 0

    for j in range(repetitions):

        x = 1 + (
            (index + 1) * 7919
            + j * 104729
        ) % 1000000

        steps = 0

        while x != 1:

            if x % 2 == 0:
                x //= 2
            else:
                x = 3 * x + 1

            steps += 1

        total += steps

    t1 = time.perf_counter_ns()

    return {
        "index": index,
        "value": total,
        "pid": os.getpid(),
        "start_ns": t0,
        "end_ns": t1,
        "cpu_ns": time.process_time_ns() - cpu0,
        "usage": get_usage()
    }


def run(p, scale, mode, count=M):

    if mode == "static":
        chunksize = max(1, count // p)

    elif mode == "medium":
        chunksize = max(1, count // (8 * p))

    elif mode == "fine":
        chunksize = 1

    else:
        raise ValueError("Unknown mode")

    args = [
        (i, scale)
        for i in range(count)
    ]

    t0 = time.perf_counter_ns()
    cpu0 = time.process_time_ns()

    with mp.Pool(p) as pool:

        rows = pool.map(
            worker,
            args,
            chunksize=chunksize
        )

    digest = hashlib.sha256()

    workers = {}

    for row in rows:

        digest.update(
            f"{row['index']}:{row['value']}\n".encode()
        )

        pid = row["pid"]

        if pid not in workers:

            workers[pid] = {
                "pid": pid,
                "tasks": 0,
                "cpu_ns": 0,
                "start_ns": row["start_ns"],
                "end_ns": row["end_ns"],
                "usage": row["usage"]
            }

        w = workers[pid]

        w["tasks"] += 1
        w["cpu_ns"] += row["cpu_ns"]

        w["start_ns"] = min(
            w["start_ns"],
            row["start_ns"]
        )

        w["end_ns"] = max(
            w["end_ns"],
            row["end_ns"]
        )

        w["usage"] = row["usage"]

    t1 = time.perf_counter_ns()

    return {
        "p": p,
        "M": count,
        "scale": scale,
        "mode": mode,
        "chunksize": chunksize,
        "start_ns": t0,
        "end_ns": t1,
        "cpu_ns": time.process_time_ns() - cpu0,
        "Tp": (t1 - t0) / 1e9,
        "sha256": digest.hexdigest(),
        "parent": get_usage(),
        "workers": list(workers.values())
    }


def calibrate():

    scale = 1

    while True:

        r = run(
            p=1,
            scale=scale,
            mode="static"
        )

        elapsed = r["Tp"]

        print(
            f"Calibration: scale={scale}, "
            f"T={elapsed:.2f}s",
            flush=True
        )

        if TARGET * 0.9 <= elapsed <= TARGET * 1.1:
            return scale

        new_scale = max(
            1,
            round(scale * TARGET / elapsed)
        )

        if new_scale == scale:
            return scale

        scale = new_scale


def previous_runtime():

    total = 0.0

    for task in [1, 2, 3]:

        path = f"logs/task{task}.jsonl"

        with open(path) as f:

            for line in f:

                if line.strip():

                    r = json.loads(line)
                    total += r["Tp"]

    return total


def print_results(rows):

    print("\nTask 4 comparison")
    print("-" * 85)

    print(
        f"{'p':>3} "
        f"{'Mode':>10} "
        f"{'Chunk':>8} "
        f"{'Time':>12} "
        f"{'Speedup':>10} "
        f"{'Efficiency':>12} "
        f"{'Karp-Flatt':>12}"
    )

    print("-" * 85)

    for r in rows:

        metric = (
            "N/A"
            if r["e"] is None
            else f"{r['e']:.6f}"
        )

        print(
            f"{r['p']:>3} "
            f"{r['mode']:>10} "
            f"{r['chunksize']:>8} "
            f"{r['Tp']:>12.2f} "
            f"{r['S']:>10.6f} "
            f"{r['E']:>12.6f} "
            f"{metric:>12}"
        )

    print("-" * 85)


def main():

    os.makedirs("logs", exist_ok=True)

    path = "logs/task4.jsonl"

    if os.path.exists(path):
        raise RuntimeError("Log already exists")

    previous = previous_runtime()

    print(
        f"Previous recorded time: {previous:.2f}s",
        flush=True
    )

    print(
        f"Remaining required time: "
        f"{max(0, 7000 - previous):.2f}s",
        flush=True
    )

    scale = calibrate()

    print("M:", M, flush=True)
    print("Scale:", scale, flush=True)

    configurations = [
        (1, "static"),
        (1, "static"),
        (1, "static"),
        (1, "static"),
        (4, "static"),
        (4, "medium"),
        (4, "fine"),
        (8, "static"),
        (8, "medium"),
        (8, "fine")
    ]

    baseline = []
    results = []

    expected_hash = None

    with open(path, "x") as f:

        for trial, (p, mode) in enumerate(
            configurations, start=1
        ):

            print(
                f"\nRunning trial={trial}/10, "
                f"p={p}, mode={mode}",
                flush=True
            )

            r = run(p, scale, mode)

            r["trial"] = trial

            if p == 1:
                baseline.append(r["Tp"])

            t1 = sum(baseline) / len(baseline)
            tp = r["Tp"]

            speedup = t1 / tp
            efficiency = speedup / p

            metric = None

            if p > 1:

                metric = (
                    p * tp - t1
                ) / (t1 * (p - 1))

            r["T1"] = t1
            r["S"] = speedup
            r["E"] = efficiency
            r["e"] = metric

            if expected_hash is None:
                expected_hash = r["sha256"]

            match = r["sha256"] == expected_hash

            f.write(json.dumps(r) + "\n")
            f.flush()
            os.fsync(f.fileno())

            results.append(r)

            print("Chunksize:", r["chunksize"])
            print(f"Time: {tp:.2f}s")
            print(f"Speedup: {speedup:.6f}")
            print(f"Efficiency: {efficiency:.6f}")

            if metric is None:
                print("Karp-Flatt: N/A")
            else:
                print(f"Karp-Flatt: {metric:.6f}")

            print("Hash:", r["sha256"])
            print("Hash match:", match)

            print(
                "Worker task distribution:",
                {
                    w["pid"]: w["tasks"]
                    for w in r["workers"]
                }
            )

            total = previous + sum(
                row["Tp"] for row in results
            )

            print(
                f"Lab accumulated time: {total:.2f}s",
                flush=True
            )

            if not match:
                raise RuntimeError("Hash mismatch")

    print_results(results)

    task_time = sum(
        r["Tp"] for r in results
    )

    total_time = previous + task_time

    print(f"\nTask 4 time: {task_time:.2f}s")

    print(
        f"Total lab time: {total_time:.2f}s"
    )

    print(
        f"Total lab minutes: {total_time / 60:.2f}"
    )

    print(
        "7000-second requirement:",
        "PASSED" if total_time >= 7000 else "NOT MET"
    )

    print("Task 4 completed", flush=True)


if __name__ == "__main__":

    mp.set_start_method("spawn")
    main()