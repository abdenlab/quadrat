"""Sample a container's cgroup and process tree while phases run.

Inside a container with its own cgroup namespace, /sys/fs/cgroup is the
container's cgroup v2 directory, so its files describe exactly the limits
`docker run --memory/--cpus` set and the usage they police:

memory.current   bytes charged now: anonymous memory and page cache both
memory.stat      the breakdown; ``anon`` is what cannot be reclaimed short
                 of the OOM killer, ``file`` is page cache the kernel can
                 drop under pressure
memory.events    ``oom_kill`` counts kills by the cgroup's OOM killer
cpu.stat         ``usage_usec`` and, under a quota, ``nr_throttled`` and
                 ``throttled_usec``

Process-tree PSS is sampled beside them, as the earlier benchmarks took it,
so the two kinds of figure can be compared.

A `Recorder` writes its report to disk after every phase and every few
seconds within one, so a run the OOM killer ends still leaves what it had
measured up to then.
"""

import json
import os
import threading
import time

CG = "/sys/fs/cgroup"
STAT_KEYS = ("anon", "file", "shmem", "file_mapped", "file_dirty", "kernel")


class Recorder(object):
    """Phases measured into one report, saved as it goes."""

    def __init__(self, path, report, interval=0.2, flush_every=2.0):
        self.path, self.report = path, report
        self.interval, self.flush_every = interval, flush_every
        self.report.setdefault("phases", {})
        self.report["limits"] = limits()
        self.report["status"] = "started"
        self._lock = threading.Lock()
        self.save()

    def save(self):
        with self._lock:
            tmp = self.path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self.report, f, indent=1, sort_keys=True)
            os.replace(tmp, self.path)

    def phase(self, name):
        return _Phase(self, name)


class _Phase(object):
    def __init__(self, rec, name):
        self.rec, self.name = rec, name
        self.stop = threading.Event()
        self.trace = []

    def __enter__(self):
        self.trace.append(sample())
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop.set()
        self.thread.join()
        self.trace.append(sample())
        self._publish(exc_type is None)
        if exc_type is not None:
            with self.rec._lock:
                self.rec.report["status"] = "failed in {}: {}: {}".format(
                    self.name, exc_type.__name__, exc
                )
            self.rec.save()
        return False

    def _summary(self, done):
        t = self.trace
        first, last = t[0], t[-1]
        wall = last["t"] - first["t"]
        cpu = (last["cpu_usec"] - first["cpu_usec"]) / 1e6
        out = {
            "wall_s": round(wall, 3),
            "cpu_s": round(cpu, 3),
            "avg_cores": round(cpu / wall, 2) if wall > 0 else None,
            "throttled_s": round(
                (last["throttled_usec"] - first["throttled_usec"]) / 1e6, 3
            ),
            "nr_throttled": last["nr_throttled"] - first["nr_throttled"],
            "samples": len(t),
            "done": done,
        }
        for k in ("current", "pss", "anon", "file", "shmem", "file_mapped"):
            out["peak_" + k + "_mib"] = round(max(s[k] for s in t) / 2**20, 1)
            out["start_" + k + "_mib"] = round(first[k] / 2**20, 1)
        out["peak_procs"] = max(s["procs"] for s in t)
        step = max(1, len(t) // 300)
        out["trace"] = [
            [
                round(s["t"] - first["t"], 2),
                round(s["anon"] / 2**20),
                round(s["file"] / 2**20),
                round(s["pss"] / 2**20),
            ]
            for s in t[::step]
        ]
        return out

    def _watch(self):
        last_flush = time.time()
        while not self.stop.wait(self.rec.interval):
            self.trace.append(sample())
            if time.time() - last_flush > self.rec.flush_every:
                self._publish(False)
                last_flush = time.time()

    def _publish(self, done):
        with self.rec._lock:
            self.rec.report["phases"][self.name] = self._summary(done)
            self.rec.report["status"] = "in " + self.name
        self.rec.save()


def limits():
    cpu = (_read("cpu.max") or "").split()
    quota = None if not cpu or cpu[0] == "max" else int(cpu[0]) / int(cpu[1])
    mem = (_read("memory.max") or "").strip()
    return {
        "memory_max": None if mem in ("", "max") else int(mem),
        "cpu_quota": quota,
        "affinity": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "os_cpu_count": os.cpu_count(),
    }


def tree_pss(root):
    kids, todo, total, n = _children(), [root], 0, 0
    while todo:
        pid = todo.pop()
        todo.extend(kids.get(pid, ()))
        try:
            with open("/proc/{}/smaps_rollup".format(pid)) as f:
                for line in f:
                    if line.startswith("Pss:"):
                        total += int(line.split()[1]) * 1024
                        n += 1
                        break
        except OSError:
            pass
    return total, n


def sample():
    stat = _kv(_read("memory.stat"))
    cpu = _kv(_read("cpu.stat"))
    pss, procs = tree_pss(os.getpid())
    s = {
        "t": time.time(),
        "current": int((_read("memory.current") or "0").strip() or 0),
        "pss": pss,
        "procs": procs,
        "cpu_usec": cpu.get("usage_usec", 0),
        "throttled_usec": cpu.get("throttled_usec", 0),
        "nr_throttled": cpu.get("nr_throttled", 0),
    }
    for k in STAT_KEYS:
        s[k] = stat.get(k, 0)
    return s


def _read(name):
    try:
        with open(os.path.join(CG, name)) as f:
            return f.read()
    except OSError:
        return None


def _kv(text):
    out = {}
    for line in (text or "").splitlines():
        k, _, v = line.partition(" ")
        try:
            out[k] = int(v)
        except ValueError:
            pass
    return out


def _children():
    kids = {}
    if not os.path.isdir("/proc"):  # off Linux: nothing to sample
        return kids
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open("/proc/{}/stat".format(name)) as f:
                ppid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        kids.setdefault(ppid, []).append(int(name))
    return kids
