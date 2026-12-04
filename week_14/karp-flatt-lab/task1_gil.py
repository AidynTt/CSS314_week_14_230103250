import os
import time
import json
import hashlib
import resource
import threading

from concurrent.futures import (
    ThreadPoolExecutor,
    ProcessPoolExecutor
)


def get_usage():
    r = resource.getrusage(resource.RUSAGE_SELF)

    return {
        "pid": os.getpid(),
        "thread_id": threading.get_ident(),
        "process_time_ns": time.process_time_ns(),
        "ru_utime": r.ru_utime,
        "ru_stime": r.ru_stime,
        "ru_maxrss": r.ru_maxrss,
        "ru_nvcsw": r.ru_nvcsw,
        "ru_nivcsw": r.ru_nivcsw
    }


def get_seed():
    return hashlib.sha256(
        f"{os.uname().nodename}:{os.getlogin()}".encode()
    ).hexdigest()


def worker(args):
    start, end, seed = args

    t0 = time.perf_counter_ns()
    cpu0 = time.process_time_ns()

    seed_value = int(seed[:16], 16)
    modulus = 1000000007
    mask = (1 << 256) - 1

    total = 0
    accepted = 0

    for i in range(start, end):
        value = (seed_value + i) % modulus

        for j in range(64):
            value = (
                value * value + i + j + 1
            ) % modulus

        digest = hashlib.sha256(
            f"{seed}:{i}:{value}".encode()
        ).digest()

        number = int.from_bytes(digest, "big")

        if number % 16 == 0:
            accepted += 1

        total = (total + number) & mask

    t1 = time.perf_counter_ns()

    return {
        "start": start,
        "end": end,
        "total": total,
        "accepted": accepted,
        "start_ns": t0,
        "end_ns": t1,
        "elapsed": (t1 - t0) / 1e9,
        "cpu_ns": time.process_time_ns() - cpu0,
        "usage": get_usage()
    }


def run(p, n, mode, seed):
    t0 = time.perf_counter_ns()
    cpu0 = time.process_time_ns()

    args = []

    for i in range(p):
        start = i * n // p
        end = (i + 1) * n // p

        args.append((start, end, seed))

    if mode == "threads":
        executor = ThreadPoolExecutor
    else:
        executor = ProcessPoolExecutor

    with executor(max_workers=p) as pool:
        rows = list(pool.map(worker, args))

    mask = (1 << 256) - 1

    total = sum(r["total"] for r in rows) & mask
    accepted = sum(r["accepted"] for r in rows)

    digest = hashlib.sha256(
        f"{total}:{accepted}:{n}".encode()
    ).hexdigest()

    t1 = time.perf_counter_ns()

    return {
        "p": p,
        "N": n,
        "mode": mode,
        "seed": seed,
        "start_ns": t0,
        "end_ns": t1,
        "cpu_ns": time.process_time_ns() - cpu0,
        "Tp": (t1 - t0) / 1e9,
        "accepted": accepted,
        "sha256": digest,
        "parent": get_usage(),
        "workers": rows
    }


def calibrate(seed):
    n = 100000

    while True:
        r = run(1, n, "processes", seed)
        t = r["Tp"]

        print(
            f"Calibration: N={n}, T={t:.2f}s",
            flush=True
        )

        if 720 <= t <= 900:
            return n

        n = max(1, int(n * 810 / t))


def main():
    os.makedirs("logs", exist_ok=True)

    seed = get_seed()
    n = calibrate(seed)

    print("N:", n, flush=True)

    expected_hash = None

    with open("logs/task1.jsonl", "x") as f:

        for mode in ["threads", "processes"]:
            baseline = []

            for p in [1, 2, 4, 8]:
                for trial in range(1, 4):

                    print(
                        f"Running mode={mode}, "
                        f"p={p}, trial={trial}",
                        flush=True
                    )

                    r = run(p, n, mode, seed)
                    r["trial"] = trial

                    if p == 1:
                        baseline.append(r["Tp"])

                    t1 = sum(baseline) / len(baseline)
                    tp = r["Tp"]

                    speedup = t1 / tp
                    efficiency = speedup / p

                    if p == 1:
                        metric = None
                    else:
                        metric = (
                            p * tp - t1
                        ) / (t1 * (p - 1))

                    r["T1"] = t1
                    r["S"] = speedup
                    r["E"] = efficiency
                    r["e"] = metric

                    if expected_hash is None:
                        expected_hash = r["sha256"]

                    match = (
                        expected_hash == r["sha256"]
                    )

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

    print("Task 1 completed")


if __name__ == "__main__":
    main()