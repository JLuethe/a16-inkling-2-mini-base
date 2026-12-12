"""Run a local benchmark with a 90 °C CPU stop and a reboot-persistent CSV."""
import csv
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import sys
from datetime import datetime, timezone

THERMAL = Path("/sys/class/thermal")
CLOCK = Path("/sys/devices/system/cpu/cpufreq/policy6/scaling_cur_freq")
CUTOFF = 90000
FAST_THROTTLE = 78000


def read_peak(sensors):
    values = [(int(sensor.read_text()), name) for name, sensor in sensors]
    if not values or any(t < 0 or t > 150000 for t, _ in values):
        raise RuntimeError("CPU temperature sensors unavailable")
    return max(values)


def ac_online():
    return any(path.exists() and path.read_text().strip() == "1"
               for path in (Path("/sys/class/power_supply/qcom-battmgr-ac/online"),
                            Path("/sys/class/power_supply/qcom-battmgr-usb/online")))


def lower_fast_cap(child):
    # Pin every thread to the lower ceiling before any worker can spawn another.
    # The fast launcher execs the CLI or server directly in this child.
    os.kill(child.pid, signal.SIGSTOP)
    event = os.waitid(os.P_PID, child.pid, os.WSTOPPED | os.WEXITED | os.WNOWAIT)
    if event.si_code != os.CLD_STOPPED:
        return False
    subprocess.run(["uclampset", "--all-tasks", "-m", "0", "-M", "560", "--pid", str(child.pid)],
                   stdout=subprocess.DEVNULL, check=True)
    os.kill(child.pid, signal.SIGCONT)
    return True


def run(log, command, require_ac=False, fast_thermal=False):
    monitor_gpu = os.environ.get("INKLING_GUARD_GPU") == "1"
    sensors = [(p.joinpath("type").read_text().strip(), p / "temp")
               for p in THERMAL.glob("thermal_zone*")
               if p.joinpath("type").read_text().startswith(("cpu-", "cpullc"))]
    if monitor_gpu:
        gpu_sensors = [(p.joinpath("type").read_text().strip(), p / "temp")
                       for p in THERMAL.glob("thermal_zone*")
                       if p.joinpath("type").read_text().startswith(("gpu-", "gpuss-"))]
        if not gpu_sensors or not sensors:
            raise RuntimeError("CPU and GPU sensors required")
        sensors.extend(gpu_sensors)
    if not command:
        raise ValueError("missing benchmark command")
    child = None
    # A directory requests a fresh unique log for a normal launcher session.
    session_log = log.is_dir()
    if session_log:
        f = tempfile.NamedTemporaryFile(mode="w", dir=log, prefix="session-", suffix=".csv", delete=False)
    else:
        f = log.open("x")
    with f:
        # Persist the directory entry as well as the temperature samples.
        directory = os.open(Path(f.name).parent, os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        writer = csv.writer(f)
        writer.writerow(["utc", "peak_cpu_gpu_c" if monitor_gpu else "peak_cpu_c", "hottest_sensor", "cpu6_khz"])
        throttled = False
        session_peak = -1
        try:
            last_write = None
            while True:
                temp, name = read_peak(sensors)
                now = datetime.now(timezone.utc)
                if temp >= CUTOFF and child is not None and child.poll() is None:
                    # Issue the stop before waiting on disk I/O for the final sample.
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                lower_cap = fast_thermal and not throttled and temp >= FAST_THROTTLE
                new_peak = fast_thermal and temp > session_peak
                session_peak = max(session_peak, temp)
                if (not session_log or last_write is None or (now - last_write).total_seconds() >= 1
                        or lower_cap or new_peak or temp >= CUTOFF):
                    writer.writerow([now.isoformat(), temp / 1000, name, CLOCK.read_text().strip()])
                    f.flush()
                    os.fsync(f.fileno())
                    last_write = now
                if temp >= CUTOFF:
                    print(f"{name} reached the 90°C benchmark cutoff", file=sys.stderr)
                    return 75
                if (require_ac or fast_thermal) and not ac_online():
                    print("Fast mode requires external power", file=sys.stderr)
                    return 75
                if child is None:
                    child = subprocess.Popen(command, start_new_session=True)
                if lower_cap:
                    if not lower_fast_cap(child):
                        return child.wait()
                    throttled = True
                    print(f"{name} at {temp/1000:.1f}°C: fast CPU cap lowered to 560 for this session",
                          file=sys.stderr, flush=True)
                try:
                    return child.wait(timeout=0.05 if fast_thermal else 0.20)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if child is not None and child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    args = sys.argv[1:]
    require_ac = args[:1] == ["--require-ac"]
    fast_thermal = args[:1] == ["--fast-thermal"]
    if require_ac or fast_thermal:
        args = args[1:]
    sys.exit(run(Path(args[0]), args[1:], require_ac, fast_thermal))
