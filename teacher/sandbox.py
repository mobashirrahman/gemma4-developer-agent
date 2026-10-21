#!/usr/bin/env python3
"""Landlock confinement helper (stdlib + ctypes, Linux >= 6.7 for TCP rules).

bwrap exists on this machine but cannot create a network namespace for an
unprivileged user (AppArmor leaves it without CAP_NET_ADMIN: "loopback: Failed
RTM_NEWADDR"), and without a netns it cannot map uids. Landlock needs no
privileges, so run_command uses it instead:

  * filesystem: read/exec only on the listed --ro paths, full access only on --rw
    paths. Everything else (the rest of /scratch, the gold patches in data/, other
    tasks' workdirs, $HOME) is not even readable.
  * network: TCP bind and connect are handled with no allowed ports, so every TCP
    connection fails with EACCES (no pip, no git remote, no HTTP). UDP is not covered
    by Landlock; with TCP blocked it does not give the agent a usable channel.
  * scope: abstract unix sockets and signals outside the sandbox are blocked.

  sandbox.py --rw DIR... --ro DIR... [--net-ok] -- cmd args...
"""
import argparse
import ctypes
import os
import sys

SYS_CREATE, SYS_ADD, SYS_RESTRICT = 444, 445, 446
FS_RO = (1 << 0) | (1 << 2) | (1 << 3)          # execute, read file, read dir
FS_ALL_V1 = (1 << 13) - 1                        # bits 0..12
FS_REFER, FS_TRUNCATE, FS_IOCTL_DEV = 1 << 13, 1 << 14, 1 << 15
NET_BIND, NET_CONNECT = 1 << 0, 1 << 1
SCOPE_UNIX, SCOPE_SIGNAL = 1 << 0, 1 << 1


class RulesetAttr(ctypes.Structure):
    _fields_ = [('fs', ctypes.c_uint64), ('net', ctypes.c_uint64), ('scoped', ctypes.c_uint64)]


class PathBeneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [('allowed', ctypes.c_uint64), ('parent_fd', ctypes.c_int32)]


def apply(rw, ro, net_ok=False):
    libc = ctypes.CDLL(None, use_errno=True)
    abi = libc.syscall(SYS_CREATE, None, 0, 1)
    if abi < 1:
        raise OSError('landlock unavailable')
    fs_all = FS_ALL_V1 | (FS_REFER if abi >= 2 else 0) | (FS_TRUNCATE if abi >= 3 else 0) \
        | (FS_IOCTL_DEV if abi >= 5 else 0)
    attr = RulesetAttr(fs_all, 0 if (net_ok or abi < 4) else (NET_BIND | NET_CONNECT),
                       (SCOPE_UNIX | SCOPE_SIGNAL) if abi >= 6 else 0)
    size = {1: 8, 2: 8, 3: 8, 4: 16, 5: 16}.get(abi, 24)
    fd = libc.syscall(SYS_CREATE, ctypes.byref(attr), size, 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), 'landlock_create_ruleset')
    for paths, access in ((ro, FS_RO), (rw, fs_all)):
        for p in paths:
            if not os.path.exists(p):
                continue
            pfd = os.open(p, os.O_PATH | os.O_CLOEXEC)
            acc = access if os.path.isdir(p) else access & ((1 << 0) | (1 << 1) | (1 << 2) | FS_TRUNCATE | FS_IOCTL_DEV)
            rule = PathBeneath(acc & fs_all, pfd)
            if libc.syscall(SYS_ADD, fd, 1, ctypes.byref(rule), 0) != 0:
                raise OSError(ctypes.get_errno(), f'landlock_add_rule {p}')
            os.close(pfd)
    if libc.prctl(38, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'no_new_privs')
    if libc.syscall(SYS_RESTRICT, fd, 0) != 0:
        raise OSError(ctypes.get_errno(), 'landlock_restrict_self')
    os.close(fd)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--rw', action='append', default=[])
    ap.add_argument('--ro', action='append', default=[])
    ap.add_argument('--net-ok', action='store_true')
    ap.add_argument('cmd', nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == '--' else a.cmd
    apply(a.rw, a.ro, a.net_ok)
    os.execvp(cmd[0], cmd)
