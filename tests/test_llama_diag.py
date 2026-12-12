"""diag_summary.py turns the pressure test's one-a-second kernel samples into rates over a phase: counters become
per-second rates from the first and last sample, the drive's request size is sectors per read, its queue depth and
busy share come from its time counters, PSI totals (microseconds) become shares of the phase, and the waiting
threads' kernel stacks are counted."""
import pytest

from research.llama_server import diag_summary as ds


def sample(t, reads, sectors, busy_ms, queue_ms, psi_us, scan, stacks=(), r=1, d=0):
    stack = "".join(f" stack={s}" for s in stacks)
    return (f"t={t} vm.pgscan_kswapd={scan} vm.pgmajfault={scan // 2} disk.reads={reads} disk.sectors={sectors} "
            f"disk.inflight=0 disk.busy_ms={busy_ms} disk.queue_ms={queue_ms} psi.memory.some={psi_us} "
            f"psi.memory.full={psi_us} psi.io.some={psi_us} psi.io.full={psi_us} cg.current={2**30} "
            f"thr.R={r} thr.D={d} thr.S=0{stack}")


def test_a_phase_becomes_rates_from_its_first_and_last_sample():
    t0, t1 = 100.0, 104.0
    reads, sectors = 1000, 1000 * 256                       # 1000 reads of 128 KiB in 4 s
    rows = ds.parse([sample(t0, 0, 0, 0, 0, 0, 0),
                     sample(t0 + 1, 500, 7, 1, 1, 1, 1),     # the middle sample does not count for the rates
                     sample(t1, reads, sectors, 3000, 8000, 2_000_000, 4096)])
    s = ds.summary(rows)
    dt = t1 - t0
    assert s["seconds"] == dt and s["samples"] == 3
    assert s["disk KiB per read"] == pytest.approx(sectors * 512 / 1024 / reads)
    assert s["disk read MiB/s"] == pytest.approx(sectors * 512 / 2**20 / dt)
    assert s["disk busy share"] == pytest.approx(3.0 / dt)
    assert s["disk requests in flight"] == pytest.approx(8.0 / dt)
    assert s["psi.memory.full share"] == pytest.approx(2.0 / dt)
    assert s["vm.pgscan_kswapd/s"] == pytest.approx(4096 / dt)
    assert s["vm.pgscan_kswapd MiB/s"] == pytest.approx(4096 * 4096 / 2**20 / dt)
    assert s["vm.pgmajfault/s"] == pytest.approx(2048 / dt)


def test_thread_states_are_averaged_and_waiting_stacks_counted():
    rows = ds.parse([sample(0, 0, 0, 0, 0, 0, 0, stacks=["a<b<c", "x<y<z"], r=2, d=2),
                     sample(1, 1, 8, 0, 0, 0, 0, stacks=["a<b<c"], r=4, d=1)])
    s = ds.summary(rows)
    assert s["threads R"] == pytest.approx(3.0) and s["threads D"] == pytest.approx(1.5)
    assert ds.top_stacks(rows) == [("a<b<c", pytest.approx(2 / 3)), ("x<y<z", pytest.approx(1 / 3))]


def test_a_phase_with_one_sample_has_no_rates():
    with pytest.raises(ValueError, match="two samples"):
        ds.summary(ds.parse([sample(0, 0, 0, 0, 0, 0, 0)]))
