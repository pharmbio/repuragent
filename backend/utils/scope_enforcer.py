'''Runtime enforcement of the scope policy, below every library the agent can import.

Agent-written Python reaches the disk through pandas, numpy, matplotlib, pathlib and a dozen
others, and none of them goes through the injected `open`. Python itself, though, raises an audit
event for each of those operations, whichever library asked: `open`, `os.remove`, `os.rename`,
`socket.connect`, `subprocess.Popen` and so on. `sys.addaudithook` lets this module judge each one
against the conversation's policy and refuse it by raising.

* The hook is installed once and cannot be removed by interpreted code.
* It acts only while a python_executor call is running (`scope_policy._active` is set), so it costs
  one context-variable read for the rest of the server.
* The flag follows the call into the threads it starts (`threading.Thread.start` is wrapped), and
  into coroutines on the shared event loop, which copy the context of the caller.
* A refusal is both raised and recorded, so a call that catches the error and carries on still
  reports what it was refused.

What it cannot see: libraries that open files in C or C++ without going through Python (RDKit's
file readers and writers, for instance). That is what an operating-system sandbox is for.
'''

from __future__ import annotations

import contextvars
import ipaddress
import os
import socket
import sys
import tempfile
import threading
from contextlib import contextmanager

from backend.utils import safe_pickle
from backend.utils.scope_policy import ScopeViolation, _active, _inside, _real, system_read_roots

_installed = False
_busy = threading.local()

# Events that start another program, or signal another process.
PROCESS_EVENTS = {
    'subprocess.Popen': 'starting a program',
    'os.system': 'running a shell command',
    'os.exec': 'replacing the process',
    'os.posix_spawn': 'starting a program',
    'os.spawn': 'starting a program',
    'os.fork': 'forking the process',
    'os.forkpty': 'forking the process',
    'os.startfile': 'starting a program',
    'os.kill': 'signalling a process',
    'os.killpg': 'signalling a process',
}

# Events that change process-wide state every conversation shares.
GLOBAL_STATE_EVENTS = {
    'os.putenv': 'setting an environment variable',
    'os.unsetenv': 'unsetting an environment variable',
    'os.chdir': 'changing the working directory',
    'os.chroot': 'changing the root directory',
}

# Events that make a second name for a file, which would reach outside the scope later.
LINK_EVENTS = {'os.symlink': 'creating a symbolic link', 'os.link': 'creating a hard link'}

# Event -> the (argument index, mode) pairs that are paths.
PATH_EVENTS = {
    'os.listdir': [(0, 'read')],
    'os.scandir': [(0, 'read')],
    'os.walk': [(0, 'read')],
    'os.fwalk': [(0, 'read')],
    'os.mkdir': [(0, 'write')],
    'os.rmdir': [(0, 'write')],
    'os.remove': [(0, 'write')],
    'os.rename': [(0, 'write'), (1, 'write')],
    'os.chmod': [(0, 'write')],
    'os.chown': [(0, 'write')],
    'os.chflags': [(0, 'write')],
    'os.truncate': [(0, 'write')],
    'os.utime': [(0, 'write')],
    'os.mkfifo': [(0, 'write')],
    'os.mknod': [(0, 'write')],
    'shutil.copyfile': [(0, 'read'), (1, 'write')],
    'shutil.copymode': [(0, 'read'), (1, 'write')],
    'shutil.copystat': [(0, 'read'), (1, 'write')],
    'shutil.copytree': [(0, 'read'), (1, 'write')],
    'shutil.move': [(0, 'write'), (1, 'write')],
    'shutil.rmtree': [(0, 'write')],
    'shutil.chown': [(0, 'write')],
    'shutil.make_archive': [(0, 'write')],
    'shutil.unpack_archive': [(0, 'read'), (1, 'write')],
    'sqlite3.connect': [(0, 'write')],
}

ENFORCED_EVENTS = (
    {'open', 'socket.connect', 'socket.bind', 'socket.sendto', 'pickle.find_class', 'ctypes.dlopen'}
    | set(PROCESS_EVENTS)
    | set(GLOBAL_STATE_EVENTS)
    | set(LINK_EVENTS)
    | set(PATH_EVENTS)
)

_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC


def _is_write_open(mode, flags):
    '''Tell a write from a read among `open` events.

    Parameters:
    ---------
    mode (str): the mode string, such as `r`, `wb` or `a+`; None for a bare `os.open`.
    flags (int): the `os.open` flags; may be None.

    Returns:
    ----------
    writing (boolean): True when the call can create, change or truncate a file.
    '''

    if isinstance(mode, str) and any(flag in mode for flag in 'wax+'):
        return True
    if isinstance(flags, int) and flags & _WRITE_FLAGS:
        return True
    return False


def _incidental(event, target):
    '''Spot an attempt that is the interpreter's housekeeping, not the agent's doing.

    The refusal still happens; it is only left out of the report, so the agent is not told off for
    something it did not do.

    Parameters:
    ---------
    event (str): the audit event.
    target (str): the path involved.

    Returns:
    ----------
    incidental (boolean): True for a bytecode cache access, or a read made to print a traceback line.
    '''

    if '__pycache__' in str(target):
        return True
    frame = sys._getframe(1)
    for _ in range(30):
        if frame is None:
            break
        if frame.f_code.co_filename.endswith(('linecache.py', 'traceback.py')):
            return True
        frame = frame.f_back
    return False


def _refuse(enforcement, event, target, mode, reason, hint=''):
    '''Record a refusal and raise it, or only record it in `log` mode.

    Parameters:
    ---------
    enforcement (Enforcement): the active enforcement.
    event (str): the audit event.
    target (str): what was attempted.
    mode (str): `read`, `write` or `connect`.
    reason (str): why it is refused.
    hint (str): what to do instead.
    '''

    violation = ScopeViolation(event, target, mode, reason, hint=hint, allowed=enforcement.policy.describe())
    if not _incidental(event, target):
        enforcement.record(violation)
    if enforcement.mode == 'enforce':
        raise violation


def _check_path(enforcement, event, path, mode):
    policy = enforcement.policy
    if path is None:
        path = '.'
    decision = policy.check(path, mode)
    if decision.allowed:
        return
    text = os.fsdecode(path) if not isinstance(path, int) else str(path)
    _refuse(enforcement, event, text, mode, decision.reason, hint=policy.hint_for(text, mode))


def _is_global_address(host, enforcement):
    '''Decide whether a connection target is a public address, or one explicitly allowed.

    Parameters:
    ---------
    host (str): an IP literal or a host name.
    enforcement (Enforcement): carries the allowed private ranges.

    Returns:
    ----------
    allowed (boolean): False for loopback, private, link-local, metadata and unspecified addresses.
    '''

    host = host.decode() if isinstance(host, bytes) else str(host)
    host = host.split('%')[0]
    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, None)
        except OSError:
            return True
        addresses = [ipaddress.ip_address(info[4][0].split('%')[0]) for info in infos]
    for address in addresses:
        if getattr(address, 'ipv4_mapped', None):
            address = address.ipv4_mapped
        if address.is_global:
            continue
        if any(address in ipaddress.ip_network(cidr, strict=False) for cidr in enforcement.allowed_cidrs):
            continue
        return False
    return True


def _check_socket(enforcement, event, args):
    address = args[1] if len(args) > 1 else None
    if event == 'socket.bind':
        _refuse(enforcement, event, str(address), 'connect', 'listening for connections is not permitted')
        return
    if enforcement.network == 'open':
        return
    if enforcement.network == 'none':
        _refuse(enforcement, event, str(address), 'connect', 'network access is disabled for this deployment')
        return
    if not isinstance(address, tuple) or not address:
        _refuse(enforcement, event, str(address), 'connect', 'only internet addresses may be contacted')
        return
    if not _is_global_address(address[0], enforcement):
        _refuse(
            enforcement,
            event,
            f'{address[0]}:{address[1] if len(address) > 1 else ""}',
            'connect',
            'private, loopback and link-local addresses are not reachable from python_executor',
            hint='Use a public API; the application and its services are not available here.',
        )


def _check_dlopen(enforcement, args):
    name = args[0] if args else None
    if name is None:
        return
    text = os.fsdecode(name)
    if os.path.isabs(text) and any(_inside(_real(text), root) for root in system_read_roots()):
        return
    _refuse(enforcement, 'ctypes.dlopen', text, 'read', 'loading native libraries is not permitted')


def _handle(enforcement, event, args):
    '''Judge one audit event against the active enforcement.

    Parameters:
    ---------
    enforcement (Enforcement): the active enforcement.
    event (str): the audit event name.
    args (tuple): its arguments.
    '''

    if event == 'open':
        path, mode, flags = args[0], args[1] if len(args) > 1 else None, args[2] if len(args) > 2 else None
        if isinstance(path, int):
            return
        _check_path(enforcement, event, path, 'write' if _is_write_open(mode, flags) else 'read')
    elif event in PATH_EVENTS:
        for index, mode in PATH_EVENTS[event]:
            if index < len(args):
                if event == 'sqlite3.connect' and str(args[index]) == ':memory:':
                    continue
                if event == 'os.truncate' and isinstance(args[index], int):
                    continue
                _check_path(enforcement, event, args[index], mode)
    elif event in PROCESS_EVENTS:
        _refuse(
            enforcement,
            event,
            event,
            'write',
            f'{PROCESS_EVENTS[event]} is not permitted',
            hint='Run the computation in-process; for scikit-learn use n_jobs=1.',
        )
    elif event in GLOBAL_STATE_EVENTS:
        _refuse(enforcement, event, event, 'write', f'{GLOBAL_STATE_EVENTS[event]} is not permitted')
    elif event in LINK_EVENTS:
        _refuse(
            enforcement,
            event,
            str(args[0]) if args else event,
            'write',
            f'{LINK_EVENTS[event]} is not permitted',
            hint='Copy the data into a new file instead.',
        )
    elif event in ('socket.connect', 'socket.sendto', 'socket.bind'):
        _check_socket(enforcement, event, args)
    elif event == 'pickle.find_class':
        if not safe_pickle.is_allowed_global(args[0], args[1]):
            _refuse(
                enforcement,
                event,
                f'{args[0]}.{args[1]}',
                'read',
                'unpickling arbitrary classes is not permitted',
                hint='Save data as CSV, Parquet or JSON instead of a pickle.',
            )
    elif event == 'ctypes.dlopen':
        _check_dlopen(enforcement, args)


def _hook(event, args):
    enforcement = _active.get()
    if enforcement is None or event not in ENFORCED_EVENTS:
        return
    # Judging an event can itself raise events (a DNS lookup, a stat); those are not judged
    if getattr(_busy, 'active', False):
        return
    _busy.active = True
    try:
        _handle(enforcement, event, args)
    except ScopeViolation:
        raise
    except Exception as exc:
        # A check that fails must not become an allow
        raise ScopeViolation(event, event, 'read', f'the scope check failed ({type(exc).__name__})') from exc
    finally:
        _busy.active = False


def install():
    '''Install the audit hook and the thread wrapper, once per process.'''

    global _installed
    if _installed:
        return
    _installed = True
    sys.addaudithook(_hook)

    original_start = threading.Thread.start

    def start(self):
        enforcement = _active.get()
        if enforcement is not None:
            original_run = self.run

            def run():
                token = _active.set(enforcement)
                try:
                    original_run()
                finally:
                    _active.reset(token)

            self.run = run
        return original_start(self)

    threading.Thread.start = start

    # Libraries that need a temporary file (openpyxl writes one per workbook part) ask tempfile for
    # a directory. While a call is checked, the answer is this conversation's own scratch folder, so
    # no call has to be allowed into the shared system temp directory.
    original_gettempdir = tempfile.gettempdir
    original_gettempdirb = tempfile.gettempdirb

    def gettempdir():
        enforcement = _active.get()
        if enforcement is None:
            return original_gettempdir()
        return enforcement.policy.scratch_dir()

    def gettempdirb():
        enforcement = _active.get()
        if enforcement is None:
            return original_gettempdirb()
        return os.fsencode(enforcement.policy.scratch_dir())

    tempfile.gettempdir = gettempdir
    tempfile.gettempdirb = gettempdirb


@contextmanager
def enforce(enforcement):
    '''Activate an enforcement for the code that runs inside the `with` block.

    Parameters:
    ---------
    enforcement (Enforcement): the policy and settings for this call.
    '''

    install()
    token = _active.set(enforcement)
    try:
        yield enforcement
    finally:
        _active.reset(token)


def run_enforced(enforcement, func):
    '''Wrap a function so it runs under an enforcement, whatever thread calls it.

    The interpreter runs the agent's code in a fresh worker thread, which does not inherit context
    variables, so the flag has to be set inside that thread.

    Parameters:
    ---------
    enforcement (Enforcement): the policy and settings for this call.
    func (callable): the work to run.

    Returns:
    ----------
    wrapped (callable): `func`, run with the enforcement active.
    '''

    def wrapped():
        with enforce(enforcement):
            result = func()
        return result

    return wrapped


def mode_is_off(mode):
    '''Say whether runtime enforcement is switched off entirely.'''

    off = mode not in ('enforce', 'log')
    return off


__all__ = ['enforce', 'install', 'mode_is_off', 'run_enforced']
