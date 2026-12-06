import subprocess
import sys
import textwrap
import time

import pytest

# Each case runs in its own interpreter, because the server exits through os._exit.
SCRIPT = textwrap.dedent("""
    import multiprocessing as mp
    import os
    import sys
    import time

    from minisgl.server.launch import _exit_when_a_worker_fails

    def crash(pid_file):
        while not os.path.exists(pid_file):  # crash only once the other worker is up
            time.sleep(0.05)
        raise RuntimeError("worker crashed")

    def finish(pid_file):
        time.sleep(0.5)

    def other_worker(pid_file, seconds):
        with open(pid_file, "w") as f:
            f.write(str(os.getpid()))
        time.sleep(seconds)

    if __name__ == "__main__":
        mp.set_start_method("spawn", force=True)
        first, shutting_down, pid_file = sys.argv[1], sys.argv[2] == "1", sys.argv[3]
        procs = [
            mp.Process(
                target=crash if first == "crash" else finish, args=(pid_file,), name="worker-a"
            ),
            # Lives forever when the crash must stop it, otherwise exits cleanly after 2s.
            mp.Process(
                target=other_worker,
                args=(pid_file, 600 if first == "crash" and not shutting_down else 2),
                name="worker-b",
            ),
        ]
        for p in procs:
            p.start()
        _exit_when_a_worker_fails(procs, lambda: shutting_down)
        print("WATCHER_RETURNED")
    """)


def _run(tmp_path, first: str, shutting_down: bool):
    script = tmp_path / "server.py"
    script.write_text(SCRIPT)
    pid_file = tmp_path / "pid"
    start = time.time()
    out = subprocess.run(
        [sys.executable, str(script), first, "1" if shutting_down else "0", str(pid_file)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    return out, int(pid_file.read_text()), time.time() - start


def _alive(pid: int) -> bool:
    # A killed worker can linger as a zombie if nothing reaps it, so read its state instead of probing with kill.
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[-1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def test_worker_crash_stops_server_and_other_workers(tmp_path):
    out, other_pid, elapsed = _run(tmp_path, "crash", shutting_down=False)
    assert out.returncode == 1, out.stdout + out.stderr
    assert "worker-a exited with code 1" in out.stdout + out.stderr
    assert "WATCHER_RETURNED" not in out.stdout
    assert elapsed < 60
    time.sleep(0.5)
    assert not _alive(other_pid)


@pytest.mark.parametrize("first,shutting_down", [("finish", False), ("crash", True)])
def test_clean_exit_or_shutdown_keeps_server(tmp_path, first, shutting_down):
    out, _, _ = _run(tmp_path, first, shutting_down)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "WATCHER_RETURNED" in out.stdout
