import os
import time
import json
import random
import hashlib
import resource
import multiprocessing as mp


STEPS = 500
TARGET = 150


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


def initial_state(n):
    rng = random.Random(314)
    return bytearray(
        rng.randrange(256) for _ in range(n)
    )


def worker(args):
    data, left, right = args

    n = len(data)
    result = bytearray(n)

    for i in range(n):
        a = data[i - 1] if i > 0 else left
        b = data[i]
        c = data[i + 1] if i < n - 1 else right

        result[i] = (a + 2 * b + c) // 4

    return result, get_usage()


def run(p, n, steps=STEPS):
    t0 = time.perf_counter_ns()
    cpu0 = time.process_time_ns()

    data = initial_state(n)
    workers = {}

    with mp.Pool(p) as pool:
        for step in range(steps):
            args = []

            for i in range(p):
                start = i * n // p
                end = (i + 1) * n // p

                left = data[(start - 1) % n]
                right = data[end % n]

                args.append((
                    data[start:end],
                    left,
                    right
                ))

            rows = pool.map(worker, args)

            data = bytearray()

            for values, usage in rows:
                data.extend(values)
                workers[usage["pid"]] = usage

    digest = hashlib.sha256(data).hexdigest()

    t1 = time.perf_counter_ns()

    return {
        "p": p,
        "N": n,
        "steps": steps,
        "mode": "ipc",
        "start_ns": t0,
        "end_ns": t1,
        "cpu_ns": time.process_time_ns() - cpu0,
        "Tp": (t1 - t0) / 1e9,
        "sha256": digest,
        "parent": get_usage(),
        "workers": list(workers.values())
    }


def calibrate():
    n = 100000

    while True:
        r = run(1, n, steps=25)

        estimated = r["Tp"] * STEPS / 25

        print(
            f"Calibration: N={n}, "
            f"estimated T={estimated:.2f}s",
            flush=True
        )

        if TARGET * 0.9 <= estimated <= TARGET * 1.1:
            return n

        n = max(
            1000,
            int(n * TARGET / estimated)
        )


def main():
    os.makedirs("logs", exist_ok=True)

    path = "logs/task2.jsonl"

    if os.path.exists(path):
        raise RuntimeError("Log already exists")

    n = calibrate()

    print("N:", n, flush=True)

    baseline = []
    expected_hash = None

    with open(path, "x") as f:
        for p in [1, 2, 4, 8]:
            for trial in range(1, 4):

                print(
                    f"Running p={p}, trial={trial}",
                    flush=True
                )

                r = run(p, n)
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

                match = expected_hash == r["sha256"]

                f.write(json.dumps(r) + "\n")
                f.flush()
                os.fsync(f.fileno())

                print(f"Time: {tp:.2f}s")
                print(f"Speedup: {speedup:.6f}")
                print(f"Efficiency: {efficiency:.6f}")

                if metric is None:
                    print("Karp-Flatt: N/A")
                else:
                    print(f"Karp-Flatt: {metric:.6f}")

                print("Hash:", r["sha256"])
                print("Hash match:", match, flush=True)

                if not match:
                    raise RuntimeError("Hash mismatch")

    print("Task 2 completed")


if __name__ == "__main__":
    mp.set_start_method("spawn")
    main()