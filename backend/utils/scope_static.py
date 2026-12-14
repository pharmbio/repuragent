'''The static pre-check: refuse code that names a path outside the scope before it runs.

It reads the agent's code as a syntax tree and judges only what can be decided from the text: a
path written as a literal, a call that is never allowed, a pickle. A path built at run time
(`base + name`) cannot be decided here and is left to the runtime hook (`scope_enforcer`), which
sees what was actually opened.

Its job is feedback. Refusing before anything has run means no half-executed script, and every
problem is reported at once so the agent rewrites the code in one pass instead of one error at a time.
'''

from __future__ import annotations

import ast
import os
import re
from collections import namedtuple
from pathlib import Path

Finding = namedtuple('Finding', ['line', 'problem', 'fix'])

# Calls whose first argument (or a `path`-like keyword) is a file to read.
READ_SINKS = frozenset(
    {
        'read_csv', 'read_table', 'read_excel', 'read_json', 'read_parquet', 'read_feather', 'read_hdf',
        'read_fwf', 'read_xml', 'read_html', 'read_orc', 'read_stata', 'read_sas', 'read_spss',
        'read_text', 'read_bytes', 'loadtxt', 'genfromtxt', 'fromfile', 'imread', 'load_workbook',
        'SDMolSupplier', 'ForwardSDMolSupplier', 'MolFromMolFile', 'MolFromPDBFile', 'MolFromMol2File',
        'SmilesMolSupplier', 'MaeMolSupplier', 'TDTMolSupplier', 'LoadSDF', 'load', 'listdir', 'scandir', 'iterdir',
    }
)

# Calls whose first argument (or a `path`-like keyword) is a file to write or change.
WRITE_SINKS = frozenset(
    {
        'to_csv', 'to_excel', 'to_json', 'to_parquet', 'to_feather', 'to_hdf', 'to_html', 'to_latex',
        'to_xml', 'to_stata', 'to_markdown', 'to_orc', 'savefig', 'save', 'savez', 'savez_compressed',
        'savetxt', 'tofile', 'write_text', 'write_bytes', 'write_html', 'write_image', 'write_json',
        'SDWriter', 'MolToFile', 'MolToImageFile', 'mkdir', 'makedirs', 'touch', 'unlink', 'rmdir',
        'ExcelWriter', 'SmilesWriter', 'PDBWriter', 'TDTWriter', 'MolToMolFile', 'MolToPDBFile',
        'MolToXYZFile', 'MolToV3KMolFile', 'WriteDrawingText', 'WriteSDF',
    }
)

SECOND_ARGUMENT_SINKS = frozenset(
    {'MolToMolFile', 'MolToPDBFile', 'MolToXYZFile', 'MolToV3KMolFile', 'MolToImageFile', 'MolToFile', 'WriteSDF'}
)

PATH_CONSTRUCTORS = frozenset({'Path', 'PurePath', 'PosixPath', 'PurePosixPath'})

# Keyword arguments that carry a path.
PATH_KEYWORDS = frozenset(
    {
        'path', 'filepath_or_buffer', 'fname', 'file', 'filename', 'fp', 'out', 'output', 'dest',
        'destination', 'path_or_buf', 'excel_writer', 'io', 'buf', 'store_path',
    }
)

# Never allowed, wherever they appear.
BANNED_CALLS = {
    'read_pickle': 'a pickle can run code when loaded',
    'to_pickle': 'a pickle can run code when loaded',
    'symlink_to': 'a link could lead outside the conversation',
    'hardlink_to': 'a link could lead outside the conversation',
    'symlink': 'a link could lead outside the conversation',
    'run_in_executor': 'it runs code on a thread outside the checked one',
    'to_thread': 'it runs code on a thread outside the checked one',
}

BANNED_IMPORTS = frozenset({'pickle', 'cPickle', '_pickle', 'shelve', 'marshal', 'dill', 'cloudpickle', 'joblib'})

_FILE_LIKE = re.compile(r'\.[A-Za-z0-9]{1,8}$')


def _callee(node):
    '''Name the function a call invokes, without its owner.'''

    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


def _prefix(node):
    '''Read the text at the start of a path expression, when it is written out.

    Parameters:
    ---------
    node (ast node): a call argument.

    Returns:
    ----------
    result (tuple): `(text, exact)`; `text` is None when the expression starts with something computed.
    '''

    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value, True
    if isinstance(node, ast.JoinedStr) and node.values and isinstance(node.values[0], ast.Constant):
        return str(node.values[0].value), len(node.values) == 1
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        text, exact = _prefix(node.left)
        return text, False if text is None else exact and isinstance(node.right, ast.Constant)
    return None, False


def _open_mode(node):
    '''Read the mode an `open(...)` call asks for, when it is a literal.'''

    candidates = node.args[1:2] + [keyword.value for keyword in node.keywords if keyword.arg == 'mode']
    for candidate in candidates:
        if isinstance(candidate, ast.Constant) and isinstance(candidate.value, str):
            return 'write' if any(flag in candidate.value for flag in 'wax+') else 'read'
    return 'read'


def _path_arguments(node, callee):
    '''Pick the arguments of a call that are file paths.

    Parameters:
    ---------
    node (ast.Call): the call.
    callee (str): the function's name.

    Returns:
    ----------
    arguments (list): the argument expressions to judge.
    '''

    arguments = []
    if isinstance(node.func, ast.Attribute) and callee == 'open':
        return arguments
    # Writers that take the thing to write first and the file second
    position = 1 if callee in SECOND_ARGUMENT_SINKS else 0
    if len(node.args) > position:
        arguments.append(node.args[position])
    arguments.extend(keyword.value for keyword in node.keywords if keyword.arg in PATH_KEYWORDS)
    return arguments


def check_code(code, policy):
    '''Find the places where code names a path outside the scope, or uses a call that is never allowed.

    Parameters:
    ---------
    code (str): the Python the agent wants to run.
    policy (ScopePolicy): the conversation's policy.

    Returns:
    ----------
    findings (list): `Finding(line, problem, fix)` for each violation; empty when the code is clean as far as it can be told from the text.
    '''

    try:
        tree = ast.parse(code)
    except SyntaxError:
        # The interpreter reports syntax errors better than we would
        return []

    findings = []
    describe = policy.describe()

    def judge(node, text, exact, mode, callee):
        line = getattr(node, 'lineno', 0)
        if text is None:
            return
        if '..' in Path(text).parts:
            findings.append(
                Finding(line, f"'{text}' climbs out of its folder with '..'", "Use a plain name; the folder is chosen by prepare_output_path and input_path.")
            )
            return
        if text.startswith('~'):
            findings.append(Finding(line, f"'{text}' is a home-directory path", describe))
            return
        if os.path.isabs(text):
            probe = text if exact else (os.path.dirname(text) or '/')
            decision = policy.check(probe, mode)
            if not decision.allowed:
                word = 'access to' if callee in PATH_CONSTRUCTORS else f'{mode} of'
                findings.append(Finding(line, f"{word} '{text}' is refused: {decision.reason}", policy.hint_for(text, mode) + ' ' + describe))
            return
        # A bare relative name resolves against the server's directory, not the conversation's
        if exact and callee in (READ_SINKS | WRITE_SINKS) and _FILE_LIKE.search(text):
            if mode == 'write':
                fix = f"Use prepare_output_path('{text}') for the path."
            else:
                fix = f"Use input_path('{text}') for the path."
            findings.append(Finding(line, f"'{text}' is a relative path, which would be resolved against the server's working directory", fix))

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module or '']
            for name in names:
                if name.split('.')[0] in BANNED_IMPORTS:
                    findings.append(
                        Finding(node.lineno, f"importing '{name}' is not allowed", 'Save data as CSV, Parquet or JSON instead of a pickle.')
                    )
            continue

        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            text, exact = _prefix(node.right)
            if text is not None and exact and os.path.isabs(text):
                judge(node, text, True, 'read', None)
            continue

        if not isinstance(node, ast.Call):
            continue
        callee = _callee(node)
        if callee is None:
            continue

        if callee in BANNED_CALLS:
            findings.append(Finding(node.lineno, f"{callee}() is not allowed: {BANNED_CALLS[callee]}", 'Use CSV, Parquet or JSON; build paths with prepare_output_path.'))
        for keyword in node.keywords:
            if keyword.arg == 'allow_pickle' and not (isinstance(keyword.value, ast.Constant) and keyword.value.value is False):
                findings.append(Finding(node.lineno, 'allow_pickle is not allowed', 'Use allow_pickle=False, or save the array as .npy without objects or as CSV.'))

        if callee == 'open' and isinstance(node.func, ast.Name):
            mode = _open_mode(node)
            if node.args:
                text, exact = _prefix(node.args[0])
                if text is not None and os.path.isabs(text):
                    judge(node, text, exact, mode, callee)
                elif text is not None and '..' in Path(text).parts:
                    judge(node, text, exact, mode, callee)
            continue

        if callee in PATH_CONSTRUCTORS:
            if node.args:
                text, exact = _prefix(node.args[0])
                if text is not None and (os.path.isabs(text) or text.startswith('~') or '..' in Path(text).parts):
                    judge(node, text, exact, 'read', callee)
            continue

        if callee in READ_SINKS or callee in WRITE_SINKS:
            mode = 'write' if callee in WRITE_SINKS else 'read'
            for argument in _path_arguments(node, callee):
                text, exact = _prefix(argument)
                judge(node, text, exact, mode, callee)

    findings.sort(key=lambda finding: finding.line)
    return findings


def format_findings(findings):
    '''Render findings as a short list the agent can act on.

    Parameters:
    ---------
    findings (list): the result of `check_code`.

    Returns:
    ----------
    text (str): one line per finding.
    '''

    lines = []
    for finding in findings:
        line = f'line {finding.line}: {finding.problem}.'
        if finding.fix:
            line += f' {finding.fix}'
        lines.append(line)
    text = '\n'.join(lines)
    return text


__all__ = ['Finding', 'check_code', 'format_findings']
