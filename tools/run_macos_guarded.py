#!/usr/bin/env python3
import argparse
import ctypes
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


class ProcessUsage(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16), ("values", ctypes.c_uint64 * 18)]


class SwapUsage(ctypes.Structure):
    _fields_ = [("total", ctypes.c_uint64), ("available", ctypes.c_uint64), ("used", ctypes.c_uint64),
               ("pageSize", ctypes.c_uint32), ("encrypted", ctypes.c_uint32)]


def main():
    parser = argparse.ArgumentParser(description="Run an owned macOS process with memory and pressure guards.")
    parser.add_argument("--max-memory-gib", type=float, default=16,
                        help="Combined child-process footprint limit in GiB (default: 16).")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if sys.platform != "darwin" or not command or not 0 < args.max_memory_gib <= 20:
        parser.error("macOS, a command, and a memory limit between 0 and 20 GiB are required")

    system = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
    system.sysctlbyname.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p, ctypes.c_size_t]
    system.sysctlbyname.restype = ctypes.c_int
    processLibrary = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    processLibrary.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    processLibrary.proc_pid_rusage.restype = ctypes.c_int

    def readSystem(name, value):
        size = ctypes.c_size_t(ctypes.sizeof(value))
        if system.sysctlbyname(name.encode(), ctypes.byref(value), ctypes.byref(size), None, 0) != 0:
            raise OSError(ctypes.get_errno(), "Cannot monitor " + name)
        return value

    def memoryPressure():
        return readSystem("kern.memorystatus_vm_pressure_level", ctypes.c_int()).value

    def swapUsed():
        return readSystem("vm.swapusage", SwapUsage()).used

    if memoryPressure() != 1:
        print("ALIEN was not started: system memory pressure is already elevated.", file=sys.stderr)
        return 1
    initialSwap = swapUsed()
    environment = os.environ.copy()
    environment.setdefault("MallocLargeCache", "0")
    root = Path(__file__).resolve().parent.parent
    buildDir = Path(environment.get("ALIEN_MACOS_BUILD_DIR", root / "build-agent-macos"))
    loaderDir = buildDir / "vcpkg_installed/arm64-macos15/lib"
    if loaderDir.is_dir():
        environment["DYLD_LIBRARY_PATH"] = str(loaderDir) + (":" + environment["DYLD_LIBRARY_PATH"] if environment.get("DYLD_LIBRARY_PATH") else "")

    process = subprocess.Popen(command, env=environment, start_new_session=True)
    members = {process.pid}
    refreshAt = 0
    reason = None
    peak = 0
    try:
        while process.poll() is None:
            now = time.monotonic()
            if now >= refreshAt:
                listing = subprocess.check_output(["ps", "-axo", "pid=,pgid="], text=True)
                members = {int(pid) for pid, group in (line.split() for line in listing.splitlines()) if int(group) == process.pid}
                refreshAt = now + 0.25
            footprint = 0
            for pid in members:
                usage = ProcessUsage()
                if processLibrary.proc_pid_rusage(pid, 2, ctypes.byref(usage)) == 0:
                    footprint += usage.values[7]
                elif pid == process.pid and process.poll() is None:
                    raise RuntimeError("Cannot monitor the ALIEN process")
            peak = max(peak, footprint)
            if memoryPressure() != 1:
                reason = "system memory pressure became elevated"
            elif swapUsed() - initialSwap > 256 * 1024**2:
                reason = "system swap grew by more than 256 MiB"
            elif footprint > args.max_memory_gib * 1024**3:
                reason = "the owned processes exceeded the memory limit"
            if reason:
                print("Stopping ALIEN: " + reason + ". Unsaved work may be lost.", file=sys.stderr, flush=True)
                return 1
            time.sleep(0.05)
        code = process.returncode
        return code if code >= 0 else 128 - code
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        reason = "resource monitoring failed"
        print(f"Stopping ALIEN: {reason}: {error}", file=sys.stderr)
        return 1
    finally:
        if reason is not None or process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        print(f"Owned process peak memory: {peak / 1024**3:.2f} GiB", file=sys.stderr)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
