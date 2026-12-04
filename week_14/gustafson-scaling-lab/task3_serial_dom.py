import os
import time
import json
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
    wid, k = args
    start = time.perf_counter_ns()

    rows = []

    for i in range(k):
        value = f"{wid}:{i}".encode()
        h = hashlib.sha256(value).digest()

        for j in range(64):
            h = hashlib.sha256(h).digest()

        key = int.from_bytes(h[:3], "big")
        score = int.from_bytes(h[3:7], "big")

        if score % 16 == 0:
            rows.append((key, score, wid, i))

    end = time.perf_counter_ns()

    return {
        "worker_id": wid,
        "candidates": k,
        "rows": rows,
        "elapsed": (end - start) / 1e9,
        "usage": get_usage()
    }


def merge_sort(rows):
    if len(rows) <= 1:
        return rows

    mid = len(rows) // 2

    left = merge_sort(rows[:mid])
    right = merge_sort(rows[mid:])

    result = []
    i = 0
    j = 0

    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1

    result.extend(left[i:])
    result.extend(right[j:])

    return result


def run(p, k):
    t0 = time.perf_counter_ns()

    with ProcessPoolExecutor(max_workers=p) as pool:
        t1 = time.perf_counter_ns()

        workers = list(pool.map(
            worker, [(i, k) for i in range(p)]
        ))

        t2 = time.perf_counter_ns()

    unique = set()
    groups = {}

    for w in workers:
        rows = w.pop("rows")
        w["filtered"] = len(rows)

        for row in rows:
            if row not in unique:
                unique.add(row)

                key = row[0]

                if key not in groups:
                    groups[key] = []

                groups[key].append(row)

    collisions = 0
    correlation = 0

    for rows in groups.values():
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                if rows[i][2] != rows[j][2]:
                    collisions += 1
                    correlation += rows[i][1] * rows[j][1]

    result = merge_sort(list(unique))

    h = hashlib.sha256()

    for row in result:
        h.update(json.dumps(row).encode())

    h.update(str(collisions).encode())
    h.update(str(correlation).encode())

    digest = h.hexdigest()

    t3 = time.perf_counter_ns()

    setup = (t1 - t0) / 1e9
    parallel = (t2 - t1) / 1e9
    reduce = (t3 - t2) / 1e9
    wall = (t3 - t0) / 1e9

    alpha = (setup + reduce) / wall

    return {
        "p": p,
        "K1": k,
        "work_ratio": p,
        "total_candidates": p * k,
        "unique_records": len(result),
        "collisions": collisions,
        "correlation": correlation,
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
        "workers": workers
    }


def calibrate():
    k = 10000

    while True:
        r = run(1, k)
        t = r["Tp"]

        print(f"Calibration: K={k}, T={t:.2f}s",
              flush=True)

        if 140 <= t <= 160:
            return k

        k = max(1, int(k * 150 / t))


def main():
    os.makedirs("logs", exist_ok=True)

    k = calibrate()
    print("K1:", k, flush=True)

    baseline = []

    with open("logs/task3.jsonl", "w") as f:
        for p in [1, 2, 4, 8]:
            for i in range(2):
                print(f"Running p={p}, trial={i + 1}",
                      flush=True)

                r = run(p, k)
                r["trial"] = i + 1

                if p == 1:
                    baseline.append(r["Tp"])

                r["Eweak"] = (
                    sum(baseline) / len(baseline) / r["Tp"]
                )

                f.write(json.dumps(r) + "\n")
                f.flush()

                print(f"Time: {r['Tp']:.2f}s")
                print(f"Reduce: {r['Treduce']:.2f}s")
                print(f"Alpha: {r['alpha']:.6f}")
                print(f"Eweak: {r['Eweak']:.6f}")
                print(f"Sscaled: {r['Sscaled']:.6f}")
                print("Collisions:", r["collisions"])
                print("Hash:", r["sha256"], flush=True)




if __name__ == "__main__":
    main()