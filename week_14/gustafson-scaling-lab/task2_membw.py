import os
import time
import math
import json
import random
import hashlib
import resource
from array import array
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
    wid, m = args

    start = time.perf_counter_ns()

    data = array("Q", [wid + 1]) * m
    rng = random.Random(wid + 314)
    mask = (1 << 64) - 1

    for sweep in range(40):
        stride = rng.randrange(1, m)

        while math.gcd(stride, m) != 1:
            stride = rng.randrange(1, m)

        pos = rng.randrange(m)

        for i in range(m):
            data[pos] = (data[pos] + pos + sweep) & mask

            pos += stride

            if pos >= m:
                pos -= m

    digest = hashlib.sha256(data).hexdigest()
    end = time.perf_counter_ns()

    return {
        "worker_id": wid,
        "elements": m,
        "bytes": m * 8,
        "elapsed": (end - start) / 1e9,
        "sha256": digest,
        "usage": get_usage()
    }


def run(p, m):
    t0 = time.perf_counter_ns()

    with ProcessPoolExecutor(max_workers=p) as pool:
        t1 = time.perf_counter_ns()

        rows = list(pool.map(
            worker, [(i, m) for i in range(p)]
        ))

        t2 = time.perf_counter_ns()

    state = "".join(r["sha256"] for r in rows)
    digest = hashlib.sha256(state.encode()).hexdigest()

    t3 = time.perf_counter_ns()

    setup = (t1 - t0) / 1e9
    parallel = (t2 - t1) / 1e9
    reduce = (t3 - t2) / 1e9
    wall = (t3 - t0) / 1e9

    alpha = (setup + reduce) / wall

    return {
        "p": p,
        "M1": m,
        "work_ratio": p,
        "total_elements": p * m,
        "total_bytes": p * m * 8,
        "sweeps": 40,
        "start_ns": t0,
        "end_ns": t3,
        "Tsetup": setup,
        "Tparallel": parallel,
        "Treduce": reduce,
        "Tp": wall,
        "alpha": alpha,
        "Sscaled": p - alpha * (p - 1),
        "sha256": digest,
        "parent": get_usage(),
        "workers": rows
    }


def calibrate():
    m = 3000000

    while True:
        r = run(1, m)
        t = r["Tp"]

        print(f"Calibration: M={m}, T={t:.2f}s",
              flush=True)

        if 140 <= t <= 160:
            return m

        new_m = max(3000000, int(m * 150 / t))

        if new_m == m:
            raise RuntimeError(
                "Calibration cannot reach target time"
            )

        m = new_m


def main():
    os.makedirs("logs", exist_ok=True)

    m = calibrate()

    print("M1:", m, flush=True)
    print("Memory per worker:", m * 8 / 1024**2,
          "MiB", flush=True)

    baseline = []

    with open("logs/task2.jsonl", "w") as f:
        for p in [1, 2, 4, 8]:
            for i in range(2):
                print(f"Running p={p}, trial={i + 1}",
                      flush=True)

                r = run(p, m)
                r["trial"] = i + 1

                if p == 1:
                    baseline.append(r["Tp"])

                r["Eweak"] = (
                    sum(baseline) / len(baseline) / r["Tp"]
                )

                f.write(json.dumps(r) + "\n")
                f.flush()

                print(f"Time: {r['Tp']:.2f}s")
                print(f"Alpha: {r['alpha']:.6f}")
                print(f"Eweak: {r['Eweak']:.6f}")
                print(f"Sscaled: {r['Sscaled']:.6f}")
                print("Hash:", r["sha256"], flush=True)

    print("Task 2 completed")


if __name__ == "__main__":
    main()