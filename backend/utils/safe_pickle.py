'''Loading a pickle without running whatever it carries.

`pickle.load` imports and calls anything the file names, so a pickle is a program. The knowledge
graph tools load `kg_<ID>.pkl` from the conversation's output folder, and an agent can write any
bytes it likes into that folder. Loading the file with `pickle.load` therefore hands the agent the
server process.

This unpickler resolves only the classes a knowledge graph is made of. `is_allowed_global` is also
what the audit hook asks when agent code reaches a pickle some other way.
'''

from __future__ import annotations

import pickle

# Top-level packages whose classes may appear in a pickle here.
ALLOWED_MODULES = frozenset(
    {
        'builtins',
        'collections',
        'copyreg',
        '_codecs',
        '_collections_abc',
        'datetime',
        'decimal',
        'fractions',
        'enum',
        'networkx',
        'pybel',
        'numpy',
        'pandas',
        'scipy',
        'sklearn',
        'rdkit',
    }
)

# The few builtins a data structure needs. Not `eval`, `exec`, `getattr`, `open`, `__import__`.
ALLOWED_BUILTINS = frozenset(
    {
        'set',
        'frozenset',
        'list',
        'dict',
        'tuple',
        'int',
        'float',
        'complex',
        'str',
        'bytes',
        'bytearray',
        'bool',
        'slice',
        'range',
        'object',
    }
)

# Names that execute or read something, wherever they live.
FORBIDDEN_NAMES = frozenset(
    {
        'eval',
        'exec',
        'compile',
        'open',
        'system',
        'popen',
        'Popen',
        'call',
        'check_call',
        'check_output',
        'run',
        'getattr',
        'setattr',
        'delattr',
        'globals',
        'locals',
        'vars',
        '__import__',
        'import_module',
        'load',
        'loads',
        'load_library',
        'read_pickle',
        'read_csv',
        'fromfile',
        'memmap',
    }
)

FORBIDDEN_MODULE_PARTS = ('f2py', 'distutils', 'testing', 'ctypeslib', 'ctypes', 'subprocess', 'os', 'sys')


def is_allowed_global(module, name):
    '''Decide whether a pickle may resolve `module.name`.

    Parameters:
    ---------
    module (str): the module a pickle refers to.
    name (str): the attribute it wants from that module.

    Returns:
    ----------
    allowed (boolean): True for a class or constructor a data structure is made of.
    '''

    module = str(module)
    name = str(name)
    top = module.split('.')[0]
    if top not in ALLOWED_MODULES:
        return False
    if name in FORBIDDEN_NAMES or name.startswith('_') and name not in ('_reconstruct', '_frombuffer', '_reconstructor'):
        return False
    if any(part in module.split('.') for part in FORBIDDEN_MODULE_PARTS):
        return False
    if top == 'builtins':
        allowed = name in ALLOWED_BUILTINS
        return allowed
    return True


class RestrictedUnpickler(pickle.Unpickler):
    '''A class that refuses to resolve any global outside the allow-list.'''

    def find_class(self, module, name):
        if not is_allowed_global(module, name):
            raise pickle.UnpicklingError(f'Refusing to load {module}.{name} from a pickle.')
        resolved = super().find_class(module, name)
        return resolved


def load(handle):
    '''Load a pickle from an open binary file, resolving only allowed classes.

    Parameters:
    ---------
    handle (file object): a file opened for binary reading.

    Returns:
    ----------
    obj (object): what the pickle held.
    '''

    obj = RestrictedUnpickler(handle).load()
    return obj


def load_path(path):
    '''Open a pickle file and load it with `load`.

    Parameters:
    ---------
    path (str): the pickle file, already checked to be inside the conversation's scope.

    Returns:
    ----------
    obj (object): what the pickle held.
    '''

    with open(path, 'rb') as handle:
        obj = load(handle)
    return obj


__all__ = ['RestrictedUnpickler', 'is_allowed_global', 'load', 'load_path']
