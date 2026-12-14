'''The scope policy: which paths agent-written Python may read and write.

One conversation may read and write its own output folder, read its own uploads, and read a short
list of read-only folders (skills, reference data) plus the files Python itself needs to run.
Everything else is refused, and refusal is a decision made here, from the resolved path, never
from anything the agent wrote.

`ScopePolicy.check` is the only place that decision is made. Three callers use it: the static
checker (`scope_static`) before a call runs, the audit hook (`scope_enforcer`) while it runs, and
the tools that take a path argument. Because they share one function they cannot disagree.

Two design rules, both learned from probes of the previous code:

* **Allow-list, never clamp.** The old `resolve_output_folder` quietly turned a bad folder into the
  scope root, so the write succeeded somewhere the agent did not ask for. A path outside the scope
  is refused with a message saying what to use instead.
* **Resolve before comparing.** `os.path.realpath` follows symlinks and `..`, so a link inside the
  scope that points outside it is judged by where it leads.
'''

from __future__ import annotations

import contextvars
import os
import site
import sys
import sysconfig
import tempfile
import threading
from collections import namedtuple
from functools import lru_cache
from pathlib import Path

from app.config import (
    DATA_ROOT,
    MEMORY_ROOT,
    PYTHON_EXTRA_READ_ROOTS,
    PYTHON_NETWORK_ALLOWED_CIDRS,
    PYTHON_NETWORK_POLICY,
    PYTHON_SCOPE_ENFORCEMENT,
    REPO_ROOT,
    RESULTS_ROOT,
    SKILLS_ROOT,
    logger,
)
from backend.utils.output_paths import (
    DEFAULT_CONVERSATION,
    conversation_output_root,
    get_current_conversation_id,
)
from backend.utils.storage_paths import thread_data_root, thread_folder_name

Decision = namedtuple('Decision', ['allowed', 'reason'])

# The real temporary directory, read once at import, before `scope_enforcer` redirects tempfile
# for the duration of a python_executor call.
REAL_TEMP_ROOT = os.path.join(tempfile.gettempdir(), 'repuragent-scratch')

ALLOWED = Decision(True, '')

# Files and folders Python and its libraries read while running. Read-only, and none of them hold
# anything a conversation should not see.
SYSTEM_READ_PATHS = (
    '/dev/null',
    '/dev/zero',
    '/dev/urandom',
    '/dev/random',
    '/etc/ssl',
    '/etc/pki',
    '/usr/lib/ssl',
    '/etc/mime.types',
    '/etc/localtime',
    '/etc/timezone',
    '/etc/fonts',
    '/usr/share/zoneinfo',
    '/usr/share/fonts',
    '/usr/share/mime',
    '/usr/share/X11/rgb.txt',
    '/System/Library/Fonts',
    '/Library/Fonts',
    '/proc/cpuinfo',
    '/proc/meminfo',
    '/sys/devices/system/cpu',
    '/sys/fs/cgroup',
)


class ScopeViolation(PermissionError):
    '''A refusal to touch something outside the conversation's scope.

    Parameters:
    ---------
    event (str): what was attempted, such as `open`, `os.remove` or `socket.connect`.
    target (str): the path or address as the agent gave it.
    mode (str): `read`, `write` or `connect`.
    reason (str): why it was refused.
    hint (str): what to do instead.
    allowed (str): a one-line description of what the conversation may touch.
    '''

    def __init__(self, event, target, mode, reason, hint='', allowed=''):
        self.event = event
        self.target = target
        self.mode = mode
        self.reason = reason
        self.hint = hint
        self.allowed = allowed
        parts = [f"Blocked {mode} of '{target}' ({event}): {reason}."]
        if allowed:
            parts.append(allowed)
        if hint:
            parts.append(hint)
        super().__init__(' '.join(parts))


class Enforcement:
    '''A class that carries one python_executor call's policy and what it refused.

    Parameters:
    ---------
    policy (ScopePolicy): the conversation's policy.
    mode (str): `enforce` raises on a violation, `log` only records it.
    network (str): `public-only`, `open` or `none`.
    allowed_cidrs (list): private ranges to allow anyway.
    '''

    def __init__(self, policy, mode='enforce', network='public-only', allowed_cidrs=()):
        self.policy = policy
        self.mode = mode
        self.network = network
        self.allowed_cidrs = tuple(allowed_cidrs)
        self.violations = []
        self._lock = threading.Lock()

    def record(self, violation):
        '''Remember one refusal, once, and log it.

        Parameters:
        ---------
        violation (ScopeViolation): the refusal to remember.
        '''

        key = (violation.event, violation.target, violation.mode)
        with self._lock:
            if any((item.event, item.target, item.mode) == key for item in self.violations):
                return
            if len(self.violations) < 20:
                self.violations.append(violation)
        logger.warning(
            'scope %s conversation=%s: %s',
            'refused' if self.mode == 'enforce' else 'would refuse',
            self.policy.conversation_id,
            violation,
        )


# The enforcement of the python_executor call this context belongs to, or None outside one. A
# context variable rather than a global so the audit hook costs nothing for the rest of the server.
_active = contextvars.ContextVar('repuragent_scope_enforcement', default=None)


def current_enforcement():
    '''Return the enforcement of the python_executor call running in this context, if any.

    Returns:
    ----------
    enforcement (Enforcement): the active one, or None.
    '''

    enforcement = _active.get()
    return enforcement


def _real(path):
    '''Resolve a path the way the operating system will: symlinks followed, `..` collapsed.'''

    resolved = os.path.realpath(os.fspath(path))
    return resolved


def _inside(resolved, root):
    inside = resolved == root or resolved.startswith(root.rstrip(os.sep) + os.sep)
    return inside


@lru_cache(maxsize=1)
def system_read_roots():
    '''Collect the places Python reads its own code and data from.

    The interpreter's libraries and the folders next to them. Deliberately not the whole prefix:
    a prefix can be an ancestor of the application, and the application holds `.env`.

    Returns:
    ----------
    roots (tuple): resolved folders and files that may be read.
    '''

    candidates = list(SYSTEM_READ_PATHS)
    paths = sysconfig.get_paths()
    for name in ('stdlib', 'platstdlib', 'purelib', 'platlib'):
        if paths.get(name):
            candidates.append(paths[name])
    candidates.extend(site.getsitepackages())
    try:
        candidates.append(site.getusersitepackages())
    except Exception:
        pass
    for prefix in {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix}:
        for sub in ('lib', 'lib64', 'share', 'ssl', 'etc/ssl'):
            candidates.append(os.path.join(prefix, sub))

    # Never an ancestor of something private, whatever the install layout
    protected = [_real(path) for path in (REPO_ROOT, DATA_ROOT, RESULTS_ROOT, MEMORY_ROOT, Path.home())]
    roots = []
    for candidate in candidates:
        resolved = _real(candidate)
        if any(_inside(item, resolved) for item in protected):
            continue
        roots.append(resolved)
    roots = tuple(sorted(set(roots)))
    return roots


class ScopePolicy:
    '''A class that decides, for one conversation, whether a path may be read or written.

    Parameters:
    ---------
    conversation_id (str): the conversation.
    upload_root (Path): the conversation's uploads, read-only.
    output_root (Path): the conversation's outputs, read and write.
    read_only_roots (list): further read-only folders, such as skills and reference data.
    scratch_root (Path): where libraries that need a temporary file put it; read and write, not shown to the user.
    '''

    def __init__(self, conversation_id, upload_root, output_root, read_only_roots=(), scratch_root=None):
        self.conversation_id = conversation_id
        self.upload_root = _real(upload_root)
        self.output_root = _real(output_root)
        self.read_only_roots = tuple(_real(root) for root in read_only_roots if Path(root).exists())
        self.scratch_root = _real(scratch_root) if scratch_root else None
        self.write_roots = (self.output_root,) + ((self.scratch_root,) if self.scratch_root else ())
        self.read_roots = (self.upload_root,) + self.write_roots + self.read_only_roots + system_read_roots()

    def scratch_dir(self):
        '''Return this conversation's temporary directory, creating it.

        Returns:
        ----------
        path (str): where `tempfile` puts files while a python_executor call runs. Created when the policy is built, because creating its parents during the call would itself be refused.
        '''

        return self.scratch_root

    def describe(self):
        '''Describe what this conversation may touch, for a message to the agent.

        Returns:
        ----------
        description (str): one sentence listing the readable and writable locations.
        '''

        extra = ''
        if self.read_only_roots:
            extra = '; read-only: ' + ', '.join(self.read_only_roots)
        description = (
            f'This conversation may read and write its output folder ({self.output_root}) '
            f'and read its uploads ({self.upload_root}){extra}.'
        )
        return description

    def find_input(self, name):
        '''Look for a file the conversation already has, by relative path or bare name.

        Parameters:
        ---------
        name (str): a relative path or a file name.

        Returns:
        ----------
        path (str): the file's absolute path, or None when the uploads, the outputs and the read-only folders do not hold it.
        '''

        if not name or os.path.isabs(name) or '..' in Path(name).parts:
            return None
        for root in (self.upload_root, self.output_root, *self.read_only_roots):
            candidate = os.path.join(root, name)
            if os.path.isfile(candidate) and _inside(_real(candidate), root):
                return _real(candidate)
        base = os.path.basename(name)
        for root in (self.upload_root, self.output_root):
            for index, found in enumerate(Path(root).rglob(base)):
                if index > 200:
                    break
                if found.is_file() and _inside(_real(found), root):
                    return _real(found)
        return None

    def hint_for(self, text, mode):
        '''Say what the agent should do instead of a refused path.

        Parameters:
        ---------
        text (str): the path as the agent gave it.
        mode (str): `read` or `write`.

        Returns:
        ----------
        hint (str): a short instruction, or an empty string.
        '''

        name = os.path.basename(text.rstrip('/\\'))
        if mode == 'write':
            hint = f"Write to the output folder with prepare_output_path('{name}')." if name else ''
            return hint
        found = self.find_input(name)
        if found:
            hint = f"A file with that name exists at {found}; use input_path('{name}')."
            return hint
        hint = "Use input_path('<file name>') for a file you uploaded or produced; it lists what exists."
        return hint

    def check(self, path, mode='read'):
        '''Decide whether a path may be read or written.

        Parameters:
        ---------
        path (str, bytes or PathLike): the path, as given. A file descriptor is allowed: it was opened by a call that was checked.
        mode (str): `read` or `write`.

        Returns:
        ----------
        decision (Decision): `allowed` and, when refused, the `reason`.
        '''

        if isinstance(path, int):
            return ALLOWED
        try:
            text = os.fsdecode(path)
        except (TypeError, ValueError):
            return Decision(False, 'it is not a valid path')
        if not text or '\x00' in text:
            return Decision(False, 'it is not a valid path')

        resolved = _real(text)
        roots = self.write_roots if mode == 'write' else self.read_roots
        if any(_inside(resolved, root) for root in roots):
            return ALLOWED

        if not os.path.isabs(text):
            reason = "a relative path is resolved against the server's working directory, not against your files"
        elif mode == 'write' and _inside(resolved, self.upload_root):
            reason = 'uploads are read-only inputs'
        else:
            reason = "it is outside this conversation's files"
        return Decision(False, reason)

    def require(self, path, mode='read', event='open'):
        '''Allow a path or raise.

        The refusal is recorded on the active enforcement, so a call that catches the error and
        carries on still reports it.

        Parameters:
        ---------
        path (str, bytes or PathLike): the path, as given.
        mode (str): `read` or `write`.
        event (str): what is being attempted, for the message.

        Returns:
        ----------
        path (str): the resolved path, when it is allowed.
        '''

        decision = self.check(path, mode)
        if decision.allowed:
            return _real(path) if not isinstance(path, int) else path

        text = os.fsdecode(path) if not isinstance(path, int) else str(path)
        violation = ScopeViolation(
            event, text, mode, decision.reason, hint=self.hint_for(text, mode), allowed=self.describe()
        )
        enforcement = _active.get()
        if enforcement is not None:
            enforcement.record(violation)
        raise violation

    def relative_name(self, value, what):
        '''Refuse a name that is absolute or climbs out with `..`.

        Parameters:
        ---------
        value (str): the file or folder name the agent gave a helper.
        what (str): which argument it was, for the message.

        Returns:
        ----------
        parts (tuple): the name's parts.
        '''

        text = os.fspath(value)
        parts = Path(text).parts
        if os.path.isabs(text) or '..' in parts or text.startswith('~'):
            violation = ScopeViolation(
                'helper',
                text,
                'write',
                f'{what} must be a plain relative name such as results.csv or figures/plot.png',
                hint="The helper puts it inside the output folder for you; do not pass a full path.",
                allowed=self.describe(),
            )
            enforcement = _active.get()
            if enforcement is not None:
                enforcement.record(violation)
            raise violation
        return parts

    def output_file(self, filename, subfolder=''):
        '''Build a path for a file inside the output folder, creating its folder.

        Parameters:
        ---------
        filename (str): a relative file name.
        subfolder (str): an optional relative folder.

        Returns:
        ----------
        path (str): the absolute path, inside the output folder.
        '''

        self.relative_name(filename, 'filename')
        if subfolder:
            self.relative_name(subfolder, 'subfolder')
        target = os.path.join(self.output_root, subfolder or '', filename)
        path = self.require(target, 'write', event='prepare_output_path')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return path

    def output_dir(self, subfolder=''):
        '''Build a folder inside the output folder, creating it.

        Parameters:
        ---------
        subfolder (str): an optional relative folder.

        Returns:
        ----------
        path (str): the absolute folder, inside the output folder.
        '''

        if subfolder:
            self.relative_name(subfolder, 'subfolder')
        target = os.path.join(self.output_root, subfolder or '')
        path = self.require(target, 'write', event='ensure_output_dir')
        os.makedirs(path, exist_ok=True)
        return path

    def input_file(self, name):
        '''Find a file the conversation owns, by name.

        Parameters:
        ---------
        name (str): a bare file name, a relative path, or an absolute path inside the scope.

        Returns:
        ----------
        path (str): the file's absolute path.
        '''

        text = os.fspath(name)
        if os.path.isabs(text):
            return self.require(text, 'read', event='input_path')
        found = self.find_input(text)
        if found is None:
            available = sorted(
                {
                    os.path.relpath(str(path), root)
                    for root in (self.upload_root, self.output_root)
                    for path in Path(root).rglob('*')
                    if path.is_file()
                }
            )
            listing = ', '.join(available[:30]) if available else 'no files yet'
            raise FileNotFoundError(f"No file named '{text}' in your uploads or outputs. Available: {listing}.")
        return found


def build_policy(conversation_id=None):
    '''Build the policy for one conversation.

    Parameters:
    ---------
    conversation_id (str): the conversation, defaulting to the ambient scope.

    Returns:
    ----------
    policy (ScopePolicy): the policy for that conversation.
    '''

    conversation_id = conversation_id or get_current_conversation_id() or DEFAULT_CONVERSATION
    output_root = conversation_output_root(conversation_id)
    upload_root = thread_data_root(conversation_id, create=False)
    policy = ScopePolicy(
        conversation_id,
        upload_root,
        output_root,
        read_only_roots=[SKILLS_ROOT, *PYTHON_EXTRA_READ_ROOTS],
        scratch_root=os.path.join(REAL_TEMP_ROOT, thread_folder_name(conversation_id)),
    )
    if policy.scratch_root:
        os.makedirs(policy.scratch_root, exist_ok=True)
    return policy


def make_enforcement(policy):
    '''Wrap a policy in the enforcement settings from configuration.

    Parameters:
    ---------
    policy (ScopePolicy): the conversation's policy.

    Returns:
    ----------
    enforcement (Enforcement): ready to be activated by `scope_enforcer.enforce`.
    '''

    enforcement = Enforcement(
        policy,
        mode=PYTHON_SCOPE_ENFORCEMENT,
        network=PYTHON_NETWORK_POLICY,
        allowed_cidrs=PYTHON_NETWORK_ALLOWED_CIDRS,
    )
    return enforcement


def as_scoped_file(value):
    '''Resolve a tool argument that may name a file, refusing a file outside the scope.

    Tools accept either a list of names or the path of a file holding them, and used to decide
    which with `os.path.isfile` and then read whatever it named.

    Parameters:
    ---------
    value (any): the tool argument.

    Returns:
    ----------
    path (str): the absolute path of an existing file inside the scope, or None when the value does not name a file (so the caller treats it as names).
    '''

    if not isinstance(value, str) or not value.strip() or len(value) > 1024 or '\n' in value or ',' in value:
        return None
    policy = build_policy()
    text = value.strip()
    if os.path.isabs(text):
        if not os.path.isfile(text):
            return None
        return policy.require(text, 'read', event='tool path')
    found = policy.find_input(text)
    return found


__all__ = [
    'ALLOWED',
    'Decision',
    'Enforcement',
    'ScopePolicy',
    'ScopeViolation',
    'as_scoped_file',
    'build_policy',
    'current_enforcement',
    'make_enforcement',
    'system_read_roots',
]
