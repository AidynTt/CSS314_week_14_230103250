import os
import time
import json
import hashlib
import resource
import multiprocessing as mp

from multiprocessing.shared_memory import SharedMemory
from task2_ipc import initial_state


STEPS = 500
N = 1768321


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


def worker(name_a, name_b, n, start, end,
           barrier, queue):

    shm_a = SharedMemory(name=name_a)
    shm_b = SharedMemory(name=name_b)

    a = shm_a.buf
    b = shm_b.buf

    t0 = time.perf_counter_ns()
    cpu0 = time.process_time_ns()

    try:
        for step in range(STEPS):

            if step % 2 == 0:
                src = a
                dst = b
            else:
                src = b
                dst = a

            for i in range(start, end):

                left = src[i - 1] if i > 0 else src[n - 1]

                center = src[i]

                right = src[i + 1] if i < n - 1 else src[0]

                dst[i] = (
                    left + 2 * center + right
                ) // 4

            barrier.wait(timeout=300)

        t1 = time.perf_counter_ns()

        queue.put({
            "pid": os.getpid(),
            "start": start,
            "end": end,
            "start_ns": t0,
            "end_ns": t1,
            "elapsed": (t1 - t0) / 1e9,
            "cpu_ns": time.process_time_ns() - cpu0,
            "usage": get_usage()
        })

    finally:
        shm_a.close()
        shm_b.close()


def run(p, n):

    t0 = time.perf_counter_ns()
    cpu0 = time.process_time_ns()

    shm_a = SharedMemory(create=True, size=n)
    shm_b = SharedMemory(create=True, size=n)

    processes = []
    workers = []

    barrier = mp.Barrier(p)
    queue = mp.Queue()

    try:
        shm_a.buf[:n] = initial_state(n)

        for i in range(p):

            start = i * n // p
            end = (i + 1) * n // p

            process = mp.Process(
                target=worker,
                args=(
                    shm_a.name,
                    shm_b.name,
                    n,
                    start,
                    end,
                    barrier,
                    queue
                )
            )

            process.start()
            processes.append(process)

        for process in processes:
            process.join()

        for process in processes:
            if process.exitcode != 0:
                raise RuntimeError(
                    f"Worker {process.pid} failed"
                )

        for _ in range(p):
            workers.append(queue.get(timeout=10))

        if STEPS % 2 == 0:
            result = bytes(shm_a.buf[:n])
        else:
            result = bytes(shm_b.buf[:n])

        digest = hashlib.sha256(result).hexdigest()

    finally:

        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join()

        queue.close()
        queue.join_thread()

        shm_a.close()
        shm_b.close()

        shm_a.unlink()
        shm_b.unlink()

    t1 = time.perf_counter_ns()

    return {
        "p": p,
        "N": n,
        "steps": STEPS,
        "mode": "shared_memory",
        "start_ns": t0,
        "end_ns": t1,
        "cpu_ns": time.process_time_ns() - cpu0,
        "Tp": (t1 - t0) / 1e9,
        "sha256": digest,
        "parent": get_usage(),
        "workers": workers
    }


def load_ipc_results():

    with open("logs/task2.jsonl") as f:
        rows = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    if len(rows) != 12:
        raise RuntimeError(
            "Task 2 must contain 12 trials"
        )

    hashes = {r["sha256"] for r in rows}

    if len(hashes) != 1:
        raise RuntimeError("Task 2 hash mismatch")

    if any(r["N"] != N for r in rows):
        raise RuntimeError("Task 2 workload mismatch")

    if any(r["steps"] != STEPS for r in rows):
        raise RuntimeError("Task 2 steps mismatch")

    return rows, rows[0]["sha256"]


def average_time(rows, p):

    values = [
        r["Tp"] for r in rows
        if r["p"] == p
    ]

    return sum(values) / len(values)


def karp_flatt(t1, tp, p):

    if p == 1:
        return None

    return (
        p * tp - t1
    ) / (t1 * (p - 1))


def compare(ipc_rows, shm_rows):

    ipc_t1 = average_time(ipc_rows, 1)
    shm_t1 = average_time(shm_rows, 1)

    print("\nIPC vs Shared Memory")
    print("-" * 76)

    print(
        f"{'p':>3} "
        f"{'IPC Time':>12} "
        f"{'SHM Time':>12} "
        f"{'IPC e(p)':>12} "
        f"{'SHM e(p)':>12} "
        f"{'IPC/SHM':>10}"
    )

    print("-" * 76)

    for p in [1, 2, 4, 8]:

        ipc_tp = average_time(ipc_rows, p)
        shm_tp = average_time(shm_rows, p)

        ipc_e = karp_flatt(ipc_t1, ipc_tp, p)
        shm_e = karp_flatt(shm_t1, shm_tp, p)

        ipc_text = (
            "N/A" if ipc_e is None
            else f"{ipc_e:.6f}"
        )

        shm_text = (
            "N/A" if shm_e is None
            else f"{shm_e:.6f}"
        )

        print(
            f"{p:>3} "
            f"{ipc_tp:>12.2f} "
            f"{shm_tp:>12.2f} "
            f"{ipc_text:>12} "
            f"{shm_text:>12} "
            f"{ipc_tp / shm_tp:>10.4f}"
        )

    print("-" * 76)

    total = sum(r["Tp"] for r in shm_rows)

    print(f"Task 3 total time: {total:.2f}s")
    print(f"Task 3 total minutes: {total / 60:.2f}")


def main():

    os.makedirs("logs", exist_ok=True)

    path = "logs/task3.jsonl"

    if os.path.exists(path):
        raise RuntimeError("Log already exists")

    ipc_rows, expected_hash = load_ipc_results()

    print("N:", N, flush=True)
    print("Steps:", STEPS, flush=True)
    print("Expected IPC hash:", expected_hash, flush=True)

    baseline = []
    results = []

    with open(path, "x") as f:

        for p in [1, 2, 4, 8]:

            for trial in range(1, 4):

                print(
                    f"Running p={p}, trial={trial}",
                    flush=True
                )

                r = run(p, N)

                r["trial"] = trial

                if p == 1:
                    baseline.append(r["Tp"])

                t1 = sum(baseline) / len(baseline)
                tp = r["Tp"]

                speedup = t1 / tp
                efficiency = speedup / p
                metric = karp_flatt(t1, tp, p)

                r["T1"] = t1
                r["S"] = speedup
                r["E"] = efficiency
                r["e"] = metric

                match = r["sha256"] == expected_hash

                r["ipc_hash_match"] = match

                f.write(json.dumps(r) + "\n")
                f.flush()
                os.fsync(f.fileno())

                results.append(r)

                print(f"Time: {tp:.2f}s")
                print(f"Speedup: {speedup:.6f}")
                print(f"Efficiency: {efficiency:.6f}")

                if metric is None:
                    print("Karp-Flatt: N/A")
                else:
                    print(f"Karp-Flatt: {metric:.6f}")

                print("Hash:", r["sha256"])
                print("IPC hash match:", match, flush=True)

                if not match:
                    raise RuntimeError(
                        "Shared Memory hash differs from IPC"
                    )

    compare(ipc_rows, results)

    print("\nTask 3 completed", flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn")
    main()