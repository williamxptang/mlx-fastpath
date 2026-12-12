"""Random O_DIRECT reads from a file: chunk size x threads -> MiB/s (read-only)."""
import mmap, os, random, sys, threading, time
path, chunk, threads, secs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
size = os.path.getsize(path) // chunk * chunk
total = [0]; lock = threading.Lock(); stop = time.time() + secs
def worker(seed):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT); buf = mmap.mmap(-1, chunk); rng = random.Random(seed); n = 0
    while time.time() < stop:
        off = rng.randrange(0, size // chunk) * chunk
        n += os.preadv(fd, [buf], off)
    os.close(fd)
    with lock: total[0] += n
ts = [threading.Thread(target=worker, args=(i,)) for i in range(threads)]
t0 = time.time(); [t.start() for t in ts]; [t.join() for t in ts]
print(f"chunk {chunk >> 10} KiB x {threads} threads: {total[0] / (time.time() - t0) / 2**20:.0f} MiB/s")
