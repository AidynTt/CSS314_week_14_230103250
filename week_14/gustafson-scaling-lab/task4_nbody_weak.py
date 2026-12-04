import os
import time
import math
import json
import random
import hashlib
import resource
import struct
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory


STEPS = 25
DT = 0.001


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


def initial_state(n):
    rng = random.Random(314)
    data = []

    for i in range(n):
        data.extend([
            rng.random(),
            rng.random(),
            0.0,
            0.0
        ])

    return data


def calculate(data, start, end, n):
    result = []

    for i in range(start, end):
        x = data[4 * i]
        y = data[4 * i + 1]
        vx = data[4 * i + 2]
        vy = data[4 * i + 3]

        ax = 0.0
        ay = 0.0

        for j in range(n):
            if i == j:
                continue

            dx = data[4 * j] - x
            dy = data[4 * j + 1] - y

            d = dx * dx + dy * dy + 0.0001
            force = 1.0 / (d * math.sqrt(d))

            ax += dx * force
            ay += dy * force

        vx += ax * DT
        vy += ay * DT

        x += vx * DT
        y += vy * DT

        result.extend([x, y, vx, vy])

    return result


def ipc_worker(args):
    data, start, end, n = args

    result = calculate(data, start, end, n)

    return result, get_usage()


def shared_worker(wid, p, n, name1, name2,
                  barrier, queue):

    shm1 = SharedMemory(name=name1)
    shm2 = SharedMemory(name=name2)

    src = shm1.buf.cast("d")
    dst = shm2.buf.cast("d")

    start = wid * n // p
    end = (wid + 1) * n // p

    t0 = time.perf_counter_ns()

    try:
        for step in range(STEPS):
            result = calculate(src, start, end, n)

            for i, value in enumerate(result):
                dst[start * 4 + i] = value

            barrier.wait()

            src, dst = dst, src

        elapsed = (
            time.perf_counter_ns() - t0
        ) / 1e9

        queue.put({
            "worker_id": wid,
            "elapsed": elapsed,
            "usage": get_usage()
        })

    except BaseException:
        barrier.abort()
        raise

    finally:
        src.release()
        dst.release()

        shm1.close()
        shm2.close()


def state_hash(data):
    h = hashlib.sha256()

    for value in data:
        h.update(struct.pack("<d", value))

    return h.hexdigest()


def run_ipc(p, n):
    t0 = time.perf_counter_ns()

    data = initial_state(n)
    workers = {}

    with mp.Pool(p) as pool:
        t1 = time.perf_counter_ns()

        for step in range(STEPS):
            args = []

            for i in range(p):
                start = i * n // p
                end = (i + 1) * n // p

                args.append((data, start, end, n))

            rows = pool.map(ipc_worker, args)

            data = []

            for values, usage in rows:
                data.extend(values)
                workers[usage["pid"]] = usage

        t2 = time.perf_counter_ns()

    digest = state_hash(data)

    t3 = time.perf_counter_ns()

    return t0, t1, t2, t3, digest, list(workers.values())


def run_shared(p, n):
    t0 = time.perf_counter_ns()

    data = initial_state(n)

    shm1 = SharedMemory(create=True, size=n * 32)
    shm2 = SharedMemory(create=True, size=n * 32)

    view1 = shm1.buf.cast("d")
    view2 = shm2.buf.cast("d")

    for i, value in enumerate(data):
        view1[i] = value

    barrier = mp.Barrier(p)
    queue = mp.Queue()
    processes = []

    try:
        for i in range(p):
            process = mp.Process(
                target=shared_worker,
                args=(
                    i, p, n,
                    shm1.name, shm2.name,
                    barrier, queue
                )
            )

            processes.append(process)

        t1 = time.perf_counter_ns()

        for process in processes:
            process.start()

        workers = []

        while len(workers) < p:
            try:
                workers.append(queue.get(timeout=1))
            except Exception as error:
                if any(
                    proc.exitcode not in (None, 0)
                    for proc in processes
                ):
                    raise RuntimeError(
                        "Shared worker failed"
                    ) from error

        for process in processes:
            process.join()

        t2 = time.perf_counter_ns()

        if STEPS % 2 == 0:
            result = list(view1[:n * 4])
        else:
            result = list(view2[:n * 4])

        digest = state_hash(result)

    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join()

        view1.release()
        view2.release()

        shm1.close()
        shm2.close()

        shm1.unlink()
        shm2.unlink()

        queue.close()
        queue.join_thread()

    t3 = time.perf_counter_ns()

    return t0, t1, t2, t3, digest, workers


def run(p, n1, mode):
    n = int(round(math.sqrt(p) * n1))

    if mode == "ipc":
        result = run_ipc(p, n)
    else:
        result = run_shared(p, n)

    t0, t1, t2, t3, digest, workers = result

    setup = (t1 - t0) / 1e9
    parallel = (t2 - t1) / 1e9
    reduce = (t3 - t2) / 1e9
    wall = (t3 - t0) / 1e9

    alpha = (setup + reduce) / wall

    return {
        "p": p,
        "mode": mode,
        "N1": n1,
        "particles": n,
        "steps": STEPS,
        "work_ratio": n * (n - 1) / (n1 * (n1 - 1)),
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
    n = 300

    while True:
        r = run(1, n, "ipc")
        t = r["Tp"]

        print(f"Calibration: N={n}, T={t:.2f}s",
              flush=True)

        if 150 <= t <= 170:
            return n

        n = max(2, int(n * math.sqrt(160 / t)))


def main():
    os.makedirs("logs", exist_ok=True)

    n1 = calibrate()

    print("N1:", n1, flush=True)

    baseline = {}
    hashes = {}

    with open("logs/task4.jsonl", "w") as f:
        for mode in ["ipc", "shared"]:
            for p in [1, 2, 4, 8]:

                print(f"Running mode={mode}, p={p}",
                      flush=True)

                r = run(p, n1, mode)
                r["trial"] = 1

                if p == 1:
                    baseline[mode] = r["Tp"]

                r["Eweak"] = baseline[mode] / r["Tp"]

                f.write(json.dumps(r) + "\n")
                f.flush()

                print("Particles:", r["particles"])
                print(f"Time: {r['Tp']:.2f}s")
                print(f"Alpha: {r['alpha']:.6f}")
                print(f"Eweak: {r['Eweak']:.6f}")
                print(f"Sscaled: {r['Sscaled']:.6f}")
                print("Hash:", r["sha256"], flush=True)

                if mode == "ipc":
                    hashes[p] = r["sha256"]
                else:
                    match = hashes[p] == r["sha256"]

                    print("Hash match:", match, flush=True)

                    if not match:
                        raise RuntimeError("Hash mismatch")

    print("Task 4 completed")


if __name__ == "__main__":
    mp.set_start_method("spawn")
    main()