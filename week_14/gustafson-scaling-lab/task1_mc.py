import os
import time
import math
import json
import random
import hashlib
import resource
from concurrent.futures import ProcessPoolExecutor


def get_usage():
    r = resource.getrusage(resource.RUSAGE_SELF)

    return {
        "pid": os.getpid(),
        "ru_utime": r.ru_utime,
        "ru_stime": r.ru_stime,
        "ru_maxrss": r.ru_maxrss,
        "ru_nvcsw": r.ru_nvcsw,
        "ru_nivcsw": r.ru_nivcsw
    }


def worker(args):
    wid, n = args

    name = f"{os.uname().nodename}:{os.getlogin()}:{wid}"
    seed = hashlib.sha256(name.encode()).hexdigest()
    rng = random.Random(int(seed, 16))

    total = 0.0
    total_sq = 0.0

    start = time.perf_counter_ns()

    for i in range(n):
        x = 0.0
        area = 0.0

        for j in range(32):
            x += rng.gauss(0, 1 / math.sqrt(32))
            area += x * x / 32

        value = math.exp(-area)
        total += value
        total_sq += value * value

    elapsed = (time.perf_counter_ns() - start) / 1e9

    return {
        "worker_id": wid,
        "total": total,
        "total_sq": total_sq,
        "elapsed": elapsed,
        "usage": get_usage()
    }


def run(p, n):
    t0 = time.perf_counter_ns()

    with ProcessPoolExecutor(max_workers=p) as pool:
        t1 = time.perf_counter_ns()
        rows = list(pool.map(worker, [(i, n) for i in range(p)]))
        t2 = time.perf_counter_ns()

    total = sum(r["total"] for r in rows)
    total_sq = sum(r["total_sq"] for r in rows)

    count = p * n
    mean = total / count

    state = json.dumps([count, total, total_sq])
    digest = hashlib.sha256(state.encode()).hexdigest()

    t3 = time.perf_counter_ns()

    setup = (t1 - t0) / 1e9
    parallel = (t2 - t1) / 1e9
    reduce = (t3 - t2) / 1e9
    wall = (t3 - t0) / 1e9

    alpha = (setup + reduce) / wall

    return {
        "p": p,
        "N1": n,
        "samples": count,
        "work_ratio": p,
        "start_ns": t0,
        "end_ns": t3,
        "Tsetup": setup,
        "Tparallel": parallel,
        "Treduce": reduce,
        "Tp": wall,
        "alpha": alpha,
        "Sscaled": p - alpha * (p - 1),
        "estimate": mean,
        "sha256": digest,
        "parent": get_usage(),
        "workers": rows
    }


def calibrate():
    n = 20000

    while True:
        r = run(1, n)
        t = r["Tp"]

        print(f"Calibration: N={n}, T={t:.2f}s", flush=True)

        if 180 <= t <= 210:
            return n

        n = max(1, int(n * 195 / t))


def main():
    os.makedirs("logs", exist_ok=True)

    n = calibrate()
    print("N1:", n, flush=True)

    baseline = []
    rows = []

    with open("logs/task1.jsonl", "w") as f:
        for p in [1, 2, 4, 8]:
            for i in range(3):
                print(f"Running p={p}, trial={i + 1}", flush=True)

                r = run(p, n)
                r["trial"] = i + 1

                if p == 1:
                    baseline.append(r["Tp"])

                r["Eweak"] = (
                    sum(baseline) / len(baseline) / r["Tp"]
                )

                rows.append(r)

                f.write(json.dumps(r) + "\n")
                f.flush()

                print(f"Time: {r['Tp']:.2f}s")
                print(f"Alpha: {r['alpha']:.6f}")
                print(f"Eweak: {r['Eweak']:.6f}")
                print(f"Sscaled: {r['Sscaled']:.6f}")
                print("Hash:", r["sha256"], flush=True)

    print("Task 1 completed")


if __name__ == "__main__":
    main()