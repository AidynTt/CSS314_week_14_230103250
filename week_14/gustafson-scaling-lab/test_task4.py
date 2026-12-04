from multiprocessing.shared_memory import SharedMemory
import multiprocessing as mp
import task4_nbody_weak as task4


def main():
    n = 6718
    shm = SharedMemory(create=True, size=n * 32)
    view = shm.buf.cast("d")

    print("Expected bytes:", n * 32)
    print("Actual bytes:", shm.size)
    print("Expected elements:", n * 4)
    print("Actual elements:", len(view))

    view.release()
    shm.close()
    shm.unlink()

    for n in [32, 33, 100]:
        ipc = task4.run_ipc(1, n)
        shared = task4.run_shared(1, n)

        print("Particles:", n)
        print("IPC:", ipc[4])
        print("Shared:", shared[4])
        print("Match:", ipc[4] == shared[4])


if __name__ == "__main__":
    mp.set_start_method("spawn")
    main()