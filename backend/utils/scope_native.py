'''Guards for the libraries that read and write files without telling Python.

The audit hook (`scope_enforcer`) sees every file Python opens. RDKit does not use Python for its
file readers and writers: `SmilesMolSupplier(path)` and `SDWriter(path)` open the file in C++, so
the hook never hears about them, and a probe read another conversation's table and wrote into its
folder. The same holds for pandas' parquet dataset writer when pyarrow is installed.

The honest fix for native input and output is an operating-system sandbox. Until one is in place
these wrappers cover the entry points that exist: each is found by name, and its path argument is
judged against the conversation's policy before the native code runs.

`wrap_attribute` is handed to the interpreter (`set_attribute_wrapper`), which calls it for every
attribute it copies into a module the agent imports. The wrappers are only in the agent's copy of a
module; the real library, and every use of it by the application, is untouched.
'''

from __future__ import annotations

import functools
import os
import re

from backend.utils.scope_enforcer import _check_path
from backend.utils.scope_policy import current_enforcement

NATIVE_PACKAGES = ('rdkit', 'openbabel')

_KEYWORDS = ('filename', 'fileName', 'fname', 'file', 'path', 'out')

_FROM_FILE = re.compile(r'^[A-Za-z0-9]+From[A-Za-z0-9]*File$')
_TO_FILE = re.compile(r'^[A-Za-z0-9]+To[A-Za-z0-9]*File$')

# Methods of a class that write a file named by their argument.
WRITING_METHODS = ('WriteDrawingText',)

_cache = {}


def classify(name):
    '''Decide whether a name is a native file reader or writer, and where its path argument is.

    Parameters:
    ---------
    name (str): the attribute's name.

    Returns:
    ----------
    result (tuple): `(mode, index)` with the mode `read` or `write` and the position of the path argument, or None for a name that is not one.
    '''

    if name.endswith('Supplier') or _FROM_FILE.match(name) or name == 'LoadSDF':
        return 'read', 0
    if name.endswith('Writer'):
        return 'write', 0
    if _TO_FILE.match(name) or name == 'WriteSDF':
        return 'write', 1
    return None


def _guard(label, mode, index):
    '''Build the check that runs before a native call.

    Parameters:
    ---------
    label (str): the library's name for the call, for the message.
    mode (str): `read` or `write`.
    index (int): where the path sits among the positional arguments.

    Returns:
    ----------
    check (callable): takes the call's arguments and refuses a path outside the scope.
    '''

    def check(args, kwargs):
        enforcement = current_enforcement()
        if enforcement is None:
            return
        candidates = []
        if len(args) > index:
            candidates.append(args[index])
        candidates.extend(kwargs[key] for key in _KEYWORDS if key in kwargs)
        for candidate in candidates:
            if isinstance(candidate, (str, bytes, os.PathLike)):
                _check_path(enforcement, label, candidate, mode)

    return check


def _wrap_function(name, function, mode, index):
    check = _guard(name, mode, index)

    def guarded(*args, **kwargs):
        check(args, kwargs)
        return function(*args, **kwargs)

    try:
        functools.update_wrapper(guarded, function)
    except (AttributeError, TypeError):
        guarded.__name__ = name
    return guarded


def _wrap_class(name, cls, constructor, methods):
    '''Subclass a native class so its constructor and file-writing methods are checked.

    Parameters:
    ---------
    name (str): the class's name.
    cls (type): the native class.
    constructor (tuple): `(mode, index)` for the constructor's path, or None.
    methods (list): names of methods that write the file their argument names.

    Returns:
    ----------
    guarded (type): a subclass, so `isinstance` against it still works for instances of the original.
    '''

    namespace = {}
    if constructor is not None:
        check = _guard(name, *constructor)

        def __init__(self, *args, **kwargs):
            check(args, kwargs)
            cls.__init__(self, *args, **kwargs)

        namespace['__init__'] = __init__

    for method in methods:
        method_check = _guard(f'{name}.{method}', 'write', 0)

        def make(method, method_check):
            original = getattr(cls, method)

            def guarded_method(self, *args, **kwargs):
                method_check(args, kwargs)
                return original(self, *args, **kwargs)

            return guarded_method

        namespace[method] = make(method, method_check)

    try:
        guarded = type(name, (cls,), namespace)
    except TypeError:
        # A class that cannot be subclassed is withheld rather than offered unguarded
        return None
    return guarded


def _unavailable(name):
    def refuse(*args, **kwargs):
        raise PermissionError(f'{name} cannot be used in python_executor: its file access cannot be checked.')

    refuse.__name__ = name
    return refuse


def wrap_attribute(module_name, attribute_name, value):
    '''Return the guarded version of a native file reader or writer, or the value unchanged.

    Parameters:
    ---------
    module_name (str): the module the attribute is being copied from.
    attribute_name (str): its name.
    value (any): the attribute.

    Returns:
    ----------
    result (any): a guarded stand-in for a file reader or writer in a native package; anything else as it came.
    '''

    if module_name.split('.')[0] not in NATIVE_PACKAGES or not callable(value):
        return value
    key = id(value)
    if key in _cache:
        return _cache[key][1]

    behaviour = classify(attribute_name)
    if isinstance(value, type):
        methods = [method for method in WRITING_METHODS if hasattr(value, method)]
        if behaviour is None and not methods:
            return value
        guarded = _wrap_class(attribute_name, value, behaviour, methods)
        result = guarded if guarded is not None else _unavailable(attribute_name)
    elif behaviour is not None:
        result = _wrap_function(attribute_name, value, *behaviour)
    else:
        return value

    # Kept alongside the original so the id cannot be reused while the entry lives
    _cache[key] = (value, result)
    return result


def guard_method(cls, method, mode, index):
    '''Replace a method of a class, in place, with one that checks its path argument first.

    This is for code inside a library that calls native input and output itself, where there is no
    module copy to wrap: the method is changed on the class, for every caller, and does nothing
    unless a python_executor call is running.

    Parameters:
    ---------
    cls (type): the class holding the method.
    method (str): the method's name.
    mode (str): `read` or `write`.
    index (int): where the path sits among the arguments after `self`.
    '''

    original = getattr(cls, method, None)
    if original is None or getattr(original, '_scope_guarded', False):
        return
    check = _guard(f'{cls.__name__}.{method}', mode, index)

    @functools.wraps(original)
    def guarded(self, *args, **kwargs):
        check(args, kwargs)
        return original(self, *args, **kwargs)

    guarded._scope_guarded = True
    setattr(cls, method, guarded)


def install_pandas_guards():
    '''Guard pandas' parquet engines, which hand a directory to pyarrow's native file system.

    A single parquet file is opened by pandas itself and so is seen by the audit hook; a directory
    (a partitioned dataset) goes straight to pyarrow. pyarrow is not in requirements.txt, but it is
    one `pip install` away and the hole would then open silently.
    '''

    try:
        from pandas.io import parquet
    except Exception:  # noqa: BLE001 - pandas without parquet support
        return
    for name in ('PyArrowImpl', 'FastParquetImpl'):
        cls = getattr(parquet, name, None)
        if cls is not None:
            guard_method(cls, 'read', 'read', 0)
            guard_method(cls, 'write', 'write', 1)


__all__ = ['classify', 'guard_method', 'install_pandas_guards', 'wrap_attribute']
