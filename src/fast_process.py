"""
Opt the current process out of Windows power throttling (EcoQoS).

On this laptop (Intel Core Ultra, Windows 11) a numba-parallel run started from a
non-foreground application is power-throttled: 10,240 dual paths took 55-128 s
wall time for 170 s of CPU time.  After the process declares that it does not
want execution-speed throttling, the same run takes about 7 s.  The call
affects only the calling process and changes no system setting.  On other
systems it does nothing.
"""
import sys


def disable_power_throttling():
    if not sys.platform.startswith("win"):
        return False
    import ctypes
    import ctypes.wintypes as wt

    class PROCESS_POWER_THROTTLING_STATE(ctypes.Structure):
        _fields_ = [("Version", wt.ULONG), ("ControlMask", wt.ULONG), ("StateMask", wt.ULONG)]

    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = wt.HANDLE
    k32.SetProcessInformation.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]
    k32.SetProcessInformation.restype = wt.BOOL
    # ProcessPowerThrottling = 4; PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x1;
    # StateMask = 0 means "this process is not throttled".
    st = PROCESS_POWER_THROTTLING_STATE(1, 0x1, 0x0)
    return bool(k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(st), ctypes.sizeof(st)))
