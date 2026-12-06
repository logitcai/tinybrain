"""Trusted Linux bootstrap: restrict the process before executing candidate code."""
import ctypes
import ctypes.util
import errno
import io
import json
import math
import os
from pathlib import Path
import platform
import resource
import sys
import sysconfig


class Ruleset(ctypes.Structure):
    _fields_ = [('handled_access_fs', ctypes.c_uint64)]


class PathRule(ctypes.Structure):
    _pack_ = 1
    _fields_ = [('allowed_access', ctypes.c_uint64), ('parent_fd', ctypes.c_int32)]


class CapHeader(ctypes.Structure):
    _fields_ = [('version', ctypes.c_uint32), ('pid', ctypes.c_int)]


class CapData(ctypes.Structure):
    _fields_ = [('effective', ctypes.c_uint32), ('permitted', ctypes.c_uint32), ('inheritable', ctypes.c_uint32)]


def checked(result, operation):
    if result < 0: raise OSError(ctypes.get_errno(), operation)
    return result


def restrict(memory_mb, cpu_seconds):
    architecture = platform.machine()
    if architecture not in ('x86_64', 'aarch64'): raise RuntimeError('Unsupported Landlock architecture')
    libc = ctypes.CDLL(None, use_errno=True)
    library = ctypes.util.find_library('seccomp')
    if not library: raise RuntimeError('libseccomp is required')
    seccomp = ctypes.CDLL(library, use_errno=True)
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]; seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    abi = checked(libc.syscall(444, ctypes.c_void_p(), ctypes.c_size_t(0), ctypes.c_uint(1)), 'Landlock unavailable')
    if abi < 1: raise RuntimeError('Landlock ABI 1 or later is required')
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    resource.setrlimit(resource.RLIMIT_AS, (memory_mb << 20, memory_mb << 20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    checked(libc.prctl(38, 1, 0, 0, 0), 'PR_SET_NO_NEW_PRIVS')
    checked(libc.prctl(4, 0, 0, 0, 0), 'PR_SET_DUMPABLE')
    handled = (1 << 13) - 1
    if abi >= 2: handled |= 1 << 13
    if abi >= 3: handled |= 1 << 14
    if abi >= 5: handled |= 1 << 15
    ruleset = Ruleset(handled)
    descriptor = checked(libc.syscall(444, ctypes.byref(ruleset), ctypes.sizeof(ruleset), 0), 'create Landlock ruleset')
    paths = [sysconfig.get_path('stdlib'), sysconfig.get_config_var('LIBDIR'), '/lib', '/lib64',
             '/usr/lib', '/usr/lib64', '/etc/ld.so.cache', '/etc/localtime', '/usr/share/zoneinfo']
    try:
        for path in sorted(set(str(Path(p).resolve()) for p in paths if p and Path(p).exists())):
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = PathRule((1 | 4 | 8) if Path(path).is_dir() else 4, fd)
                checked(libc.syscall(445, descriptor, 1, ctypes.byref(rule), 0), 'add Landlock path')
            finally: os.close(fd)
        checked(libc.syscall(446, descriptor, 0), 'restrict Landlock process')
    finally: os.close(descriptor)
    # Keeping UID permits stdlib imports from an interpreter installed under /root.
    # Clear every capability; no_new_privs and seccomp forbid regaining privilege.
    header = CapHeader(0x20080522, 0); capabilities = (CapData * 2)()
    checked(libc.syscall(126 if architecture == 'x86_64' else 91, ctypes.byref(header), ctypes.byref(capabilities)), 'clear capabilities')
    context = seccomp.seccomp_init(0x00050000 | errno.EPERM)
    if not context: raise RuntimeError('Cannot create seccomp filter')
    allowed = '''read write readv writev close close_range fstat newfstatat stat lstat statx lseek
        readlink readlinkat getdents64 access faccessat faccessat2 open openat openat2
        mmap mmap2 mprotect munmap brk mremap madvise rt_sigaction rt_sigprocmask rt_sigreturn
        sigaltstack clock_gettime clock_gettime64 clock_nanosleep nanosleep gettimeofday time
        getpid getppid gettid getuid geteuid getgid getegid getresuid getresgid getgroups getcwd
        fcntl fcntl64 dup dup2 dup3 poll ppoll select pselect6 epoll_create1 epoll_ctl epoll_wait
        futex futex_time64 getrandom uname sysinfo sched_getaffinity sched_yield getrusage
        getrlimit ugetrlimit arch_prctl set_tid_address set_robust_list rseq capget exit exit_group'''.split()
    try:
        for name in allowed:
            number = seccomp.seccomp_syscall_resolve_name(name.encode())
            if number >= 0:
                result = seccomp.seccomp_rule_add(context, 0x7fff0000, number, 0)
                if result < 0: raise RuntimeError(f'Cannot allow syscall {name}: {result}')
        if seccomp.seccomp_load(context) < 0: raise RuntimeError('Cannot load seccomp filter')
    finally: seccomp.seccomp_release(context)
    return dict(landlock_abi=abi, capabilities_cleared=True, filesystem='runtime-read-only',
                network=False, subprocesses=False, writable_paths=False, output_limit_bytes=65536)


def main():
    payload = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    boot_fd = int(sys.argv[2]) if len(sys.argv) > 2 else -1
    done_fd = int(sys.argv[3]) if len(sys.argv) > 3 else -1
    memory_mb = int(payload['memory_mb'])
    cpu_seconds = max(1, math.ceil(payload['timeout']))
    profile_only = bool(payload.get('profile_only'))
    code = payload['code']
    tests = payload.get('tests') or ''
    cases = payload.get('cases')
    sentinel = payload.get('sentinel') or ''
    del payload
    try:
        profile = restrict(memory_mb, cpu_seconds)
    except Exception as error:
        message = repr(error)
        if boot_fd >= 0:
            try:
                os.write(boot_fd, message.encode('utf-8', errors='replace')[:4000])
            finally:
                os.close(boot_fd)
        else:
            print('SANDBOX_BOOTSTRAP_ERROR ' + message, file=sys.stderr)
        raise SystemExit(125)
    if boot_fd >= 0:
        os.close(boot_fd)
    if profile_only:
        print(json.dumps(profile))
        return
    source = compile(code, '<candidate>', 'exec')
    if cases is not None:
        del code, tests
        results = []
        real_in, real_out, real_err = sys.stdin, sys.stdout, sys.stderr
        for case_stdin in cases:
            buf_in = io.StringIO(case_stdin)
            buf_out = io.StringIO()
            buf_err = io.StringIO()
            sys.stdin, sys.stdout, sys.stderr = buf_in, buf_out, buf_err
            ok = True
            err_msg = ''
            try:
                exec(source, {'__name__': '__main__', '__builtins__': __builtins__})
            except SystemExit as se:
                ok = se.code in (0, None)
                if not ok:
                    err_msg = f'SystemExit({se.code})'
            except Exception as exc:
                ok = False
                err_msg = f'{type(exc).__name__}: {exc}'
            out_text = buf_out.getvalue()[:8192]
            err_text = (buf_err.getvalue() + ('\n' + err_msg if err_msg else '')).strip()[:1000]
            results.append({'ok': ok, 'output': out_text if ok else (out_text + '\n' + err_text).strip()})
        sys.stdin, sys.stdout, sys.stderr = real_in, real_out, real_err
        print(json.dumps({'results': results}, ensure_ascii=False), flush=True)
        if done_fd >= 0 and sentinel:
            try:
                os.write(done_fd, sentinel.encode('utf-8'))
            finally:
                os.close(done_fd)
        return
    harness = compile(tests, '<tests>', 'exec') if tests else None
    del code, tests
    namespace = {'__name__': '__main__', '__builtins__': __builtins__}
    exec(source, namespace)
    if harness is not None:
        exec(harness, namespace)
        if done_fd >= 0 and sentinel:
            try:
                os.write(done_fd, sentinel.encode('utf-8'))
            finally:
                os.close(done_fd)


if __name__ == '__main__': main()
