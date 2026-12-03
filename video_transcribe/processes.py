"""Detached worker process launchers.

The Windows launcher chooses the same-user shell as the worker's parent so a
Codex/SDK-owned nested job cannot terminate it when the client exits.
"""
from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class WorkerProcess:
    pid: int
    launch_mode: str


def spawn_worker(args, *, cwd, env, startup_timeout: float = 0.2) -> WorkerProcess:
    command=[str(value) for value in args]
    if os.name != "nt":
        child=subprocess.Popen(command,cwd=str(cwd),env=env,stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                               start_new_session=True,close_fds=True)
        return WorkerProcess(child.pid,"posix_new_session")
    return _spawn_windows(command,cwd,env,startup_timeout)


def _spawn_windows(args, cwd, env, startup_timeout):
    import ctypes
    from ctypes import wintypes

    PROCESS_CREATE_PROCESS=0x0080
    PROC_THREAD_ATTRIBUTE_PARENT_PROCESS=0x00020000
    EXTENDED_STARTUPINFO_PRESENT=0x00080000
    CREATE_UNICODE_ENVIRONMENT=0x00000400
    DETACHED_PROCESS=0x00000008
    CREATE_NEW_PROCESS_GROUP=0x00000200
    STARTF_USESHOWWINDOW=0x00000001
    SW_HIDE=0
    WAIT_OBJECT_0=0x00000000
    WAIT_TIMEOUT=0x00000102
    STILL_ACTIVE=259
    INVALID_HANDLE_VALUE=ctypes.c_void_p(-1).value

    class STARTUPINFO(ctypes.Structure):
        _fields_=[("cb",wintypes.DWORD),("lpReserved",wintypes.LPWSTR),
                  ("lpDesktop",wintypes.LPWSTR),("lpTitle",wintypes.LPWSTR),
                  ("dwX",wintypes.DWORD),("dwY",wintypes.DWORD),
                  ("dwXSize",wintypes.DWORD),("dwYSize",wintypes.DWORD),
                  ("dwXCountChars",wintypes.DWORD),("dwYCountChars",wintypes.DWORD),
                  ("dwFillAttribute",wintypes.DWORD),("dwFlags",wintypes.DWORD),
                  ("wShowWindow",wintypes.WORD),("cbReserved2",wintypes.WORD),
                  ("lpReserved2",ctypes.POINTER(ctypes.c_ubyte)),
                  ("hStdInput",wintypes.HANDLE),("hStdOutput",wintypes.HANDLE),
                  ("hStdError",wintypes.HANDLE)]

    class STARTUPINFOEX(ctypes.Structure):
        _fields_=[("StartupInfo",STARTUPINFO),("lpAttributeList",ctypes.c_void_p)]

    class PROCESS_INFORMATION(ctypes.Structure):
        _fields_=[("hProcess",wintypes.HANDLE),("hThread",wintypes.HANDLE),
                  ("dwProcessId",wintypes.DWORD),("dwThreadId",wintypes.DWORD)]

    kernel32=ctypes.WinDLL("kernel32",use_last_error=True)
    user32=ctypes.WinDLL("user32",use_last_error=True)
    kernel32.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    kernel32.OpenProcess.restype=wintypes.HANDLE
    kernel32.CloseHandle.argtypes=[wintypes.HANDLE]
    kernel32.CloseHandle.restype=wintypes.BOOL
    kernel32.InitializeProcThreadAttributeList.argtypes=[ctypes.c_void_p,wintypes.DWORD,wintypes.DWORD,ctypes.POINTER(ctypes.c_size_t)]
    kernel32.InitializeProcThreadAttributeList.restype=wintypes.BOOL
    kernel32.UpdateProcThreadAttribute.argtypes=[ctypes.c_void_p,wintypes.DWORD,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.POINTER(ctypes.c_size_t)]
    kernel32.UpdateProcThreadAttribute.restype=wintypes.BOOL
    kernel32.DeleteProcThreadAttributeList.argtypes=[ctypes.c_void_p]
    kernel32.CreateProcessW.argtypes=[wintypes.LPCWSTR,wintypes.LPWSTR,ctypes.c_void_p,ctypes.c_void_p,
                                      wintypes.BOOL,wintypes.DWORD,ctypes.c_void_p,wintypes.LPCWSTR,
                                      ctypes.POINTER(STARTUPINFOEX),ctypes.POINTER(PROCESS_INFORMATION)]
    kernel32.CreateProcessW.restype=wintypes.BOOL
    kernel32.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD]
    kernel32.WaitForSingleObject.restype=wintypes.DWORD
    kernel32.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
    kernel32.GetExitCodeProcess.restype=wintypes.BOOL
    user32.GetShellWindow.restype=wintypes.HWND
    user32.GetWindowThreadProcessId.argtypes=[wintypes.HWND,ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype=wintypes.DWORD

    shell=user32.GetShellWindow()
    if not shell:
        raise RuntimeError("Could not locate the interactive Windows shell; detached worker startup is unavailable.")
    shell_pid=wintypes.DWORD()
    if not user32.GetWindowThreadProcessId(shell,ctypes.byref(shell_pid)) or not shell_pid.value:
        raise RuntimeError("Could not identify the interactive Windows shell process.")
    try:
        import psutil
        current_user=psutil.Process(os.getpid()).username()
        shell_user=psutil.Process(shell_pid.value).username()
    except Exception as exc:
        raise RuntimeError(f"Could not verify the shell process owner: {exc}") from exc
    if current_user.casefold()!=shell_user.casefold():
        raise RuntimeError("The interactive shell belongs to another user; refusing to launch a detached worker under it.")
    parent=kernel32.OpenProcess(PROCESS_CREATE_PROCESS,False,shell_pid.value)
    if not parent:
        raise ctypes.WinError(ctypes.get_last_error())
    attr_size=ctypes.c_size_t()
    initialized=False
    info=PROCESS_INFORMATION()
    try:
        kernel32.InitializeProcThreadAttributeList(None,1,0,ctypes.byref(attr_size))
        attr_buffer=ctypes.create_string_buffer(attr_size.value)
        attr_list=ctypes.cast(attr_buffer,ctypes.c_void_p)
        if not kernel32.InitializeProcThreadAttributeList(attr_list,1,0,ctypes.byref(attr_size)):
            raise ctypes.WinError(ctypes.get_last_error())
        initialized=True
        parent_value=wintypes.HANDLE(parent)
        if not kernel32.UpdateProcThreadAttribute(attr_list,0,PROC_THREAD_ATTRIBUTE_PARENT_PROCESS,
                                                  ctypes.byref(parent_value),ctypes.sizeof(parent_value),None,None):
            raise ctypes.WinError(ctypes.get_last_error())
        startup=STARTUPINFOEX()
        startup.StartupInfo.cb=ctypes.sizeof(STARTUPINFOEX)
        startup.StartupInfo.dwFlags=STARTF_USESHOWWINDOW
        startup.StartupInfo.wShowWindow=SW_HIDE
        startup.lpAttributeList=attr_list
        env_items=[f"{key}={value}" for key,value in sorted(env.items(),key=lambda item:item[0].casefold())]
        env_block=ctypes.create_unicode_buffer("\0".join(env_items)+"\0\0")
        command_line=ctypes.create_unicode_buffer(subprocess.list2cmdline(args))
        created=kernel32.CreateProcessW(args[0],command_line,None,None,False,
                                        EXTENDED_STARTUPINFO_PRESENT|CREATE_UNICODE_ENVIRONMENT|DETACHED_PROCESS|CREATE_NEW_PROCESS_GROUP,
                                        ctypes.cast(env_block,ctypes.c_void_p),str(cwd),
                                        ctypes.byref(startup),ctypes.byref(info))
        if not created:
            raise ctypes.WinError(ctypes.get_last_error())
        wait_ms=max(1,int(startup_timeout*1000))
        wait_result=kernel32.WaitForSingleObject(info.hProcess,wait_ms)
        if wait_result==WAIT_OBJECT_0:
            exit_code=wintypes.DWORD()
            kernel32.GetExitCodeProcess(info.hProcess,ctypes.byref(exit_code))
            raise RuntimeError(f"Detached worker exited during startup with code {exit_code.value}.")
        if wait_result!=WAIT_TIMEOUT:
            raise ctypes.WinError(ctypes.get_last_error())
        return WorkerProcess(int(info.dwProcessId),"windows_shell_parent")
    finally:
        if info.hThread: kernel32.CloseHandle(info.hThread)
        if info.hProcess: kernel32.CloseHandle(info.hProcess)
        if initialized: kernel32.DeleteProcThreadAttributeList(attr_list)
        kernel32.CloseHandle(parent)
