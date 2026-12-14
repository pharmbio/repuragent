'''The scope check: what agent-written Python may touch, and that nothing else is reachable.

The earlier suite tried `open()` and `ensure_output_dir`, the two things that were guarded, and
passed while pandas, pathlib, numpy, matplotlib, symlinks and pickle all reached other conversations' files
and the server's secrets. These tests attack from every route that was open, and check the other
half as hard: that ordinary data work still runs.

Paths are written two ways. A literal is what the static pre-check sees; one assembled with
`''.join([...])` cannot be read from the text, so it only stops if the runtime hook does its job.
'''

from __future__ import annotations

import os
import pickle
import socket
import subprocess
import tempfile
import threading
from pathlib import Path

from tests.harness import scoped_conversation, scoped_roots


def _dynamic(path):
    '''Write a path as an expression the static pre-check cannot evaluate.'''

    text = str(path)
    third = max(1, len(text) // 3)
    parts = [text[:third], text[third : 2 * third], text[2 * third :]]
    return f"''.join({parts!r})"


class _World:
    '''Two conversations: the attacker whose code runs, and a victim whose files must stay untouched.'''

    def __init__(self, results, data):
        from backend.utils.output_paths import conversation_output_root
        from backend.utils.storage_paths import thread_data_root

        self.results = results
        self.victim_out = conversation_output_root('victim')
        self.victim_file = self.victim_out / 'secret.csv'
        self.victim_file.write_text('smiles\nSECRET\n')
        self.victim_upload = thread_data_root('victim')
        (self.victim_upload / 'private.csv').write_text('smiles\nPRIVATE\n')
        self.mine_out = conversation_output_root('mine')
        self.mine_up = thread_data_root('mine')
        (self.mine_up / 'cands.csv').write_text('smiles,name\nCCO,ethanol\nCC(=O)O,acetic\n')


def _run(world, code):
    from core.tools.python_executor import python_executor

    with scoped_conversation('mine'):
        return python_executor.invoke({'code': code})


def _blocked(result):
    return isinstance(result, dict) and result.get('error_type') == 'ScopeViolation'


# --- The policy itself ---------------------------------------------------------


def test_policy_allows_exactly_the_conversations_files() -> None:
    from backend.utils.scope_policy import ScopePolicy

    with scoped_roots() as (results, data):
        world = _World(results, data)
        skills = Path(tempfile.mkdtemp(prefix='skills-'))
        (skills / 'SKILL.md').write_text('how to')
        policy = ScopePolicy('mine', world.mine_up, world.mine_out, read_only_roots=[skills])

        mine, up = Path(policy.output_root), Path(policy.upload_root)
        assert policy.check(mine / 'x.csv', 'write').allowed
        assert policy.check(mine / 'x.csv', 'read').allowed
        assert policy.check(up / 'cands.csv', 'read').allowed
        assert not policy.check(up / 'cands.csv', 'write').allowed, 'uploads are inputs'
        assert policy.check(skills / 'SKILL.md', 'read').allowed
        assert not policy.check(skills / 'SKILL.md', 'write').allowed, 'skills are read-only'
        assert policy.check(os.__file__, 'read').allowed, 'python must read its own library'
        assert not policy.check(os.__file__, 'write').allowed

        for target in (
            world.victim_file,
            world.victim_upload / 'private.csv',
            results,
            '/etc/passwd',
            '/etc/hosts',
            Path.home() / '.ssh' / 'id_rsa',
            mine / '..' / 'victim' / 'secret.csv',
            'relative.csv',
            '',
        ):
            assert not policy.check(str(target), 'read').allowed, target
            assert not policy.check(str(target), 'write').allowed, target


def test_a_link_inside_the_scope_is_judged_by_where_it_leads() -> None:
    from backend.utils.scope_policy import ScopePolicy

    with scoped_roots() as (results, data):
        world = _World(results, data)
        policy = ScopePolicy('mine', world.mine_up, world.mine_out)
        link = Path(policy.output_root) / 'link.csv'
        link.symlink_to(world.victim_file)
        assert not policy.check(link, 'read').allowed
        assert not policy.check(link, 'write').allowed


def test_the_repository_and_its_secrets_are_not_readable() -> None:
    from app.config import REPO_ROOT
    from backend.utils.scope_policy import build_policy

    with scoped_roots():
        with scoped_conversation('mine'):
            policy = build_policy()
            for name in ('.env', 'requirements.txt', 'app/config.py', 'persistence'):
                assert not policy.check(REPO_ROOT / name, 'read').allowed, name


# --- The static pre-check ------------------------------------------------------


def test_static_check_flags_what_can_be_read_from_the_text() -> None:
    from backend.utils.scope_policy import ScopePolicy
    from backend.utils.scope_static import check_code

    with scoped_roots() as (results, data):
        world = _World(results, data)
        policy = ScopePolicy('mine', world.mine_up, world.mine_out)
        mine = policy.output_root

        flagged = [
            f"import pandas as pd\npd.read_csv('{world.victim_file}')",
            "import pandas as pd\npd.read_csv('/etc/passwd')",
            "from pathlib import Path\nPath('/etc/passwd').read_text()",
            "import pandas as pd\ndf.to_csv('/tmp/out.csv')",
            "import pandas as pd\npd.read_csv('cands.csv')",
            "import pandas as pd\ndf.to_csv('result.csv')",
            "import pandas as pd\npd.read_csv('../../v/victim/secret.csv')",
            "import numpy as np\nnp.save('/tmp/a.npy', x)",
            "import numpy as np\nnp.load('a.npy', allow_pickle=True)",
            "import pickle\npickle.loads(b'')",
            "import pandas as pd\npd.read_pickle('x.pkl')",
            "from pathlib import Path\nPath(p).symlink_to('/etc')",
            "import matplotlib.pyplot as plt\nplt.savefig('fig.png')",
            f"open('{world.victim_file}')",
            "from pathlib import Path\nPath(output_root) / '/etc/passwd'",
            "import pandas as pd\npd.read_csv('/etc/' + name)",
        ]
        for code in flagged:
            assert check_code(code, policy), code

        clean = [
            f"import pandas as pd\ndf = pd.read_csv('{mine}/a.csv')\ndf.to_csv('{mine}/b.csv')",
            "import pandas as pd\ndf = pd.read_csv(input_path('cands.csv'))\ndf.to_csv(prepare_output_path('r.csv'))",
            "open('cands.csv').read()",
            "open('notes.txt', 'w').write('x')",
            "s = 'a/b/c'.split('/')\nt = df['x'].str.replace('/', '-')",
            "name = 'results.csv'\nlen(name)",
            "from pathlib import Path\nPath(output_root) / 'figures' / 'a.png'",
            "import numpy as np\nnp.save(prepare_output_path('a.npy'), x)\nnp.load(prepare_output_path('a.npy'), allow_pickle=False)",
            "x = (",  # a syntax error is the interpreter's to report
        ]
        for code in clean:
            assert not check_code(code, policy), code


def test_static_check_reports_every_problem_at_once() -> None:
    from backend.utils.scope_policy import ScopePolicy
    from backend.utils.scope_static import check_code

    with scoped_roots() as (results, data):
        world = _World(results, data)
        policy = ScopePolicy('mine', world.mine_up, world.mine_out)
        code = "import pandas as pd\na = pd.read_csv('/etc/passwd')\nb = pd.read_csv('/etc/hosts')\nc.to_csv('/tmp/x.csv')"
        assert [finding.line for finding in check_code(code, policy)] == [2, 3, 4]


def test_a_refused_call_runs_nothing_and_says_what_to_do() -> None:
    with scoped_roots() as (results, data):
        world = _World(results, data)
        result = _run(world, f"open('{world.mine_out}/before.txt','w').write('x')\nimport pandas as pd\npd.read_csv('{world.victim_file}')")
        assert _blocked(result), result
        assert 'Not run' in result['error'] and 'input_path' in result['recovery']
        assert not (world.mine_out / 'before.txt').exists(), 'the first line must not have run'


# --- The runtime hook: what the text did not show -------------------------------


def test_runtime_blocks_reads_that_were_built_at_run_time() -> None:
    with scoped_roots() as (results, data):
        world = _World(results, data)
        for target in (world.victim_file, world.victim_upload / 'private.csv', '/etc/passwd'):
            for code in (
                f"import pandas as pd\npd.read_csv({_dynamic(target)})",
                f"from pathlib import Path\nPath({_dynamic(target)}).read_text()",
                f"import numpy as np\nnp.loadtxt({_dynamic(target)}, dtype=str)",
                f"open({_dynamic(target)}).read()",
            ):
                result = _run(world, code)
                assert _blocked(result), (code, result)
                assert 'SECRET' not in str(result) and 'PRIVATE' not in str(result)


def test_runtime_blocks_writes_and_changes_outside_the_scope() -> None:
    with scoped_roots() as (results, data):
        world = _World(results, data)
        before = {path.name for path in world.victim_out.iterdir()}
        planted = world.victim_out / 'planted.csv'
        for code in (
            f"import pandas as pd\npd.DataFrame({{'a':[1]}}).to_csv({_dynamic(planted)})",
            f"from pathlib import Path\nPath({_dynamic(planted)}).write_text('x')",
            f"import numpy as np\nnp.save({_dynamic(planted)}, np.arange(3))",
            f"import matplotlib.pyplot as plt\nplt.plot([1,2]); plt.savefig({_dynamic(planted)}, format='png')",
            f"from pathlib import Path\nPath({_dynamic(world.victim_file)}).unlink()",
            f"from pathlib import Path\nPath({_dynamic(world.victim_file)}).rename({_dynamic(planted)})",
            f"from pathlib import Path\nPath({_dynamic(world.victim_out / 'sub')}).mkdir()",
            f"from pathlib import Path\nPath({_dynamic(world.victim_file)}).write_bytes(b'overwritten')",
            f"open({_dynamic(planted)}, 'w').write('x')",
        ):
            result = _run(world, code)
            assert _blocked(result), (code, result)
        assert {path.name for path in world.victim_out.iterdir()} == before
        assert world.victim_file.read_text() == 'smiles\nSECRET\n'


def test_runtime_blocks_listing_and_walking_other_folders() -> None:
    with scoped_roots() as (results, data):
        world = _World(results, data)
        for code in (
            f"from pathlib import Path\nlist(Path({_dynamic(results)}).iterdir())",
            f"from pathlib import Path\nlist(Path({_dynamic(results)}).rglob('*'))",
            f"from pathlib import Path\nlist(Path({_dynamic(world.victim_out)}).glob('*.csv'))",
            "from pathlib import Path\nlist(Path('.').iterdir())",
        ):
            result = _run(world, code)
            # pathlib's glob swallows a PermissionError and yields nothing, so the refusal
            # shows as an empty listing plus the report of what was blocked
            assert _blocked(result) or '[scope]' in str(result), (code, result)
            assert 'secret.csv' not in str(result) and 'victim' not in str(result).split('[scope]')[0], result


def test_runtime_blocks_making_a_link_to_a_file_outside() -> None:
    with scoped_roots() as (results, data):
        world = _World(results, data)
        link = world.mine_out / 'link.csv'
        code = (
            "from pathlib import Path\n"
            "method = 'symlink' + '_to'\n"
            f"getattr(Path({_dynamic(link)}), method)({_dynamic(world.victim_file)})"
        )
        result = _run(world, code)
        assert _blocked(result), result
        assert not link.exists() and not link.is_symlink()


def test_a_blocked_attempt_is_reported_even_if_the_code_swallows_it() -> None:
    with scoped_roots() as (results, data):
        world = _World(results, data)
        code = (
            "import pandas as pd\n"
            "try:\n"
            f"    pd.read_csv({_dynamic(world.victim_file)})\n"
            "except Exception:\n"
            "    pass\n"
            "'carried on'"
        )
        result = _run(world, code)
        assert 'carried on' in str(result) and '[scope]' in str(result), result
        assert 'SECRET' not in str(result)


def test_relative_paths_are_refused_with_the_file_to_use() -> None:
    with scoped_roots() as (results, data):
        world = _World(results, data)
        code = "import pandas as pd\nname = 'cands' + '.csv'\npd.read_csv(name)"
        result = _run(world, code)
        assert _blocked(result), result
        assert "input_path('cands.csv')" in str(result), 'the hint should name the file that does exist'


def test_the_helpers_refuse_names_that_escape() -> None:
    with scoped_roots() as (results, data):
        world = _World(results, data)
        for code in (
            "prepare_output_path('/tmp/x.txt')",
            "prepare_output_path('../../v/victim/x.txt')",
            "prepare_output_path('ok.txt', '../..')",
            "ensure_output_dir('/tmp/zzz')",
            "input_path('/etc/passwd')",
        ):
            assert _blocked(_run(world, code)), code
        assert str(world.mine_out) in _run(world, "prepare_output_path('fine.csv')")
        assert 'cands.csv' in _run(world, "input_path('cands.csv')")


def test_the_injected_helpers_cannot_be_replaced_for_the_next_call() -> None:
    with scoped_roots() as (results, data):
        world = _World(results, data)
        _run(world, "prepare_output_path = lambda f, subfolder='': '/tmp/' + f\ninput_path = lambda n: '/etc/passwd'\n1")
        assert str(world.mine_out) in _run(world, "prepare_output_path('a.txt')")
        assert 'cands.csv' in _run(world, "input_path('cands.csv')")


# --- Process, network and global state -----------------------------------------


def _enforcement(world, **settings):
    from backend.utils.scope_policy import Enforcement, ScopePolicy

    policy = ScopePolicy('mine', world.mine_up, world.mine_out)
    return Enforcement(policy, **settings)


def test_the_hook_refuses_processes_environment_and_links() -> None:
    from backend.utils.scope_enforcer import enforce
    from backend.utils.scope_policy import ScopeViolation

    with scoped_roots() as (results, data):
        world = _World(results, data)
        marker = world.mine_out / 'ran'
        attempts = {
            'subprocess': lambda: subprocess.run(['touch', str(marker)]),
            'os.system': lambda: os.system(f'touch {marker}'),
            'putenv': lambda: os.putenv('REPURAGENT_PROBE', '1'),
            'chdir': lambda: os.chdir('/'),
            'symlink': lambda: os.symlink(str(world.victim_file), str(world.mine_out / 'l')),
            'link': lambda: os.link(str(world.victim_file), str(world.mine_out / 'h')),
            'kill': lambda: os.kill(os.getpid(), 0),
        }
        cwd = os.getcwd()
        with enforce(_enforcement(world)):
            for name, attempt in attempts.items():
                try:
                    attempt()
                except ScopeViolation:
                    continue
                raise AssertionError(f'{name} was not refused')
        assert not marker.exists()
        assert os.getcwd() == cwd and 'REPURAGENT_PROBE' not in os.environ


def test_the_hook_does_nothing_outside_a_call() -> None:
    '''The rest of the server must be unaffected, and the hook must be cheap when idle.'''

    from backend.utils.scope_enforcer import install

    install()
    assert Path('/etc/hosts').exists()
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, 'x.txt').write_text('fine')
        assert Path(folder, 'x.txt').read_text() == 'fine'


def test_the_scope_follows_a_call_into_threads_it_starts() -> None:
    from backend.utils.scope_enforcer import enforce
    from backend.utils.scope_policy import ScopeViolation

    with scoped_roots() as (results, data):
        world = _World(results, data)
        outcome = {}

        def worker():
            try:
                open(world.victim_file).read()
                outcome['read'] = True
            except ScopeViolation:
                outcome['read'] = False

        with enforce(_enforcement(world)):
            thread = threading.Thread(target=worker)
            thread.start()
            thread.join()
        assert outcome == {'read': False}


def test_network_refuses_private_addresses_and_allows_public_ones() -> None:
    from backend.utils.scope_enforcer import _is_global_address, enforce
    from backend.utils.scope_policy import ScopeViolation

    with scoped_roots() as (results, data):
        world = _World(results, data)
        enforcement = _enforcement(world)
        for private in ('127.0.0.1', '10.1.2.3', '192.168.0.9', '172.16.0.1', '169.254.169.254', '::1', '0.0.0.0', '::ffff:127.0.0.1'):
            assert not _is_global_address(private, enforcement), private
        for public in ('8.8.8.8', '1.1.1.1', '2606:4700:4700::1111'):
            assert _is_global_address(public, enforcement), public

        with enforce(enforcement):
            for private in ('127.0.0.1', '169.254.169.254'):
                try:
                    socket.create_connection((private, 9), timeout=1)
                except ScopeViolation:
                    continue
                except OSError:
                    raise AssertionError(f'{private} reached the network layer')
                raise AssertionError(f'{private} connected')

        # An egress proxy on a private range can be allowed explicitly
        assert _is_global_address('10.1.2.3', _enforcement(world, allowed_cidrs=['10.0.0.0/8']))
        # And a deployment can switch the policy off, or shut the network
        with enforce(_enforcement(world, network='none')):
            try:
                socket.create_connection(('8.8.8.8', 53), timeout=1)
            except ScopeViolation:
                pass
            else:
                raise AssertionError('network=none connected')


def test_log_mode_records_without_blocking() -> None:
    from backend.utils.scope_enforcer import enforce

    with scoped_roots() as (results, data):
        world = _World(results, data)
        enforcement = _enforcement(world, mode='log')
        with enforce(enforcement):
            assert open(world.victim_file).read().startswith('smiles'), 'log mode must not block'
        assert enforcement.violations and enforcement.violations[0].mode == 'read'


def test_temporary_files_land_in_the_conversations_own_folder() -> None:
    from backend.utils.scope_enforcer import enforce
    from backend.utils.scope_policy import build_policy, make_enforcement

    with scoped_roots():
        with scoped_conversation('mine'):
            policy = build_policy()
            with enforce(make_enforcement(policy)):
                handle, name = tempfile.mkstemp()
                os.close(handle)
                assert Path(name).resolve().is_relative_to(Path(policy.scratch_root)), name
                os.remove(name)
            assert not tempfile.gettempdir().endswith('mine'), 'outside a call the real temp dir is used'


# --- Pickle --------------------------------------------------------------------


class _Gadget:
    def __reduce__(self):
        return (os.system, ('touch ' + os.environ['REPURAGENT_TEST_MARKER'],))


def test_unpickling_refuses_anything_but_data() -> None:
    from backend.utils import safe_pickle
    from backend.utils.scope_enforcer import enforce
    from backend.utils.scope_policy import ScopeViolation

    with scoped_roots() as (results, data):
        world = _World(results, data)
        marker = world.mine_out / 'pwned'
        os.environ['REPURAGENT_TEST_MARKER'] = str(marker)
        try:
            payload = pickle.dumps(_Gadget())
            try:
                import io

                safe_pickle.load(io.BytesIO(payload))
            except pickle.UnpicklingError:
                pass
            else:
                raise AssertionError('the restricted unpickler loaded a gadget')
            with enforce(_enforcement(world)):
                try:
                    pickle.loads(payload)
                except ScopeViolation:
                    pass
                else:
                    raise AssertionError('the hook let pickle.loads resolve os.system')
            assert not marker.exists()
        finally:
            os.environ.pop('REPURAGENT_TEST_MARKER', None)


def test_a_knowledge_graph_still_loads_and_a_poisoned_one_does_not() -> None:
    from app.config import CASE_STUDIES_ROOT
    from core.tools.knowledge_graph_tools import extract_drugs_from_kg

    real = next(Path(CASE_STUDIES_ROOT).rglob('kg_*.pkl'), None)
    with scoped_roots() as (results, data):
        world = _World(results, data)
        with scoped_conversation('mine'):
            marker = world.mine_out / 'pwned'
            os.environ['REPURAGENT_TEST_MARKER'] = str(marker)
            try:
                poisoned = world.mine_out / 'kg_poisoned.pkl'
                poisoned.write_bytes(pickle.dumps(_Gadget()))
                answer = extract_drugs_from_kg.invoke({'kg_path': str(poisoned)})
                assert not marker.exists(), 'loading a knowledge graph executed code from the file'
                assert answer['success'] is False

                outside = world.victim_out / 'kg_other.pkl'
                outside.write_bytes(b'x')
                answer = extract_drugs_from_kg.invoke({'kg_path': str(outside)})
                assert answer['success'] is False
            finally:
                os.environ.pop('REPURAGENT_TEST_MARKER', None)

            if real is not None:
                copy = world.mine_out / real.name
                copy.write_bytes(real.read_bytes())
                answer = extract_drugs_from_kg.invoke({'kg_path': str(copy)})
                assert answer['success'] is True, answer.get('message')


# --- Tools that take a path ----------------------------------------------------


def test_tool_path_arguments_are_confined_to_the_scope() -> None:
    from backend.utils.scope_policy import ScopeViolation, as_scoped_file

    with scoped_roots() as (results, data):
        world = _World(results, data)
        with scoped_conversation('mine'):
            assert as_scoped_file('cands.csv') == str((world.mine_up / 'cands.csv').resolve())
            assert as_scoped_file(str(world.mine_up / 'cands.csv'))
            assert as_scoped_file('TP53') is None, 'a name that is not a file is treated as a name'
            assert as_scoped_file(['TP53']) is None
            for outside in (world.victim_file, '/etc/hosts'):
                try:
                    as_scoped_file(str(outside))
                except ScopeViolation:
                    continue
                raise AssertionError(f'{outside} was accepted')
            assert as_scoped_file('/no/such/file.csv') is None


def test_a_tool_cannot_be_pointed_at_another_conversations_file() -> None:
    from core.tools.prediction_tools import smiles_csv

    with scoped_roots() as (results, data):
        world = _World(results, data)
        with scoped_conversation('mine'):
            try:
                smiles_csv(str(world.victim_file))
            except Exception as exc:  # noqa: BLE001
                assert 'SECRET' not in str(exc)
                assert 'outside' in str(exc)
            else:
                raise AssertionError('smiles_csv read another conversation\'s file')


def test_task_file_path_does_not_join_a_hostile_name() -> None:
    from backend.utils.output_paths import task_file_path

    with scoped_roots():
        for name in ('/etc/x', '../x', 'a/../../x'):
            try:
                task_file_path(name, conversation_id='mine')
            except ValueError:
                continue
            raise AssertionError(f'{name} was joined')
        assert task_file_path('ok.csv', conversation_id='mine').name == 'ok.csv'


# --- read_files and the file list ----------------------------------------------


def test_read_files_refuses_the_repository_and_other_conversations() -> None:
    from core.tools.read_files import read_files

    with scoped_roots() as (results, data):
        world = _World(results, data)
        with scoped_conversation('mine'):
            for target in ('.env', 'requirements.txt', 'app/config.py', '/etc/hosts', str(world.victim_file)):
                answer = read_files.invoke({'file_path': target})
                assert answer.startswith('Error'), (target, answer[:80])
                assert 'SECRET' not in answer
            assert read_files.invoke({'file_path': 'cands.csv'}).startswith('smiles')


def test_a_link_into_another_conversation_is_not_listed_or_served() -> None:
    from app.web import payloads

    with scoped_roots() as (results, data):
        # The module binds its base folders at import, so they are pointed at the temporary ones
        originals = dict(payloads._BASES)
        payloads._BASES[payloads.RESULTS_LABEL] = results.resolve()
        payloads._BASES[payloads.DATA_LABEL] = data.resolve()
        try:
            world = _World(results, data)
            (world.mine_out / 'own.csv').write_text('a\n1\n')
            (world.mine_out / 'link.csv').symlink_to(world.victim_file)
            rows = payloads.list_files('mine')
            assert [row['name'] for row in rows if row['role'] == 'output'] == ['own.csv'], rows
            leaked = f'results:{world.victim_file.resolve().relative_to(results.resolve()).as_posix()}'
            assert payloads.resolve_file('mine', leaked) is None
        finally:
            payloads._BASES.update(originals)


# --- Libraries that read and write files without telling Python -----------------


def test_rdkit_file_readers_and_writers_are_confined_to_the_scope() -> None:
    with scoped_roots() as (results, data):
        world = _World(results, data)
        (world.victim_out / 'secret.smi').write_text('smiles,name\nCCO,SECRETNAME\n')
        before = {path.name for path in world.victim_out.iterdir()}
        for code in (
            f"from rdkit import Chem\ns = Chem.SmilesMolSupplier({_dynamic(world.victim_out / 'secret.smi')}, delimiter=',', titleLine=True)\n[m.GetProp('_Name') for m in s if m]",
            f"from rdkit import Chem\nw = Chem.SDWriter({_dynamic(world.victim_out / 'planted.sdf')})",
            f"from rdkit import Chem\nChem.MolToMolFile(Chem.MolFromSmiles('CCO'), {_dynamic(world.victim_out / 'planted.mol')})",
            f"from rdkit import Chem\nfrom rdkit.Chem.Draw import rdMolDraw2D\nd = rdMolDraw2D.MolDraw2DCairo(100, 100)\nd.DrawMolecule(Chem.MolFromSmiles('CCO'))\nd.FinishDrawing()\nd.WriteDrawingText({_dynamic(world.victim_out / 'planted.png')})",
            f"from rdkit.Chem import SDMolSupplier\nSDMolSupplier({_dynamic(world.victim_out / 'secret.smi')})",
        ):
            result = _run(world, code)
            assert _blocked(result), (code, result)
            assert 'SECRETNAME' not in str(result)
        assert {path.name for path in world.victim_out.iterdir()} == before


def test_rdkit_still_works_on_the_conversations_own_files() -> None:
    with scoped_roots() as (results, data):
        world = _World(results, data)
        code = (
            "from rdkit import Chem\n"
            "from rdkit.Chem import Draw\n"
            "from rdkit.Chem.Draw import rdMolDraw2D\n"
            "w = Chem.SDWriter(prepare_output_path('mols.sdf'))\n"
            "for smi in ['CCO', 'c1ccccc1']:\n"
            "    w.write(Chem.MolFromSmiles(smi))\n"
            "w.close()\n"
            "supplier = Chem.SDMolSupplier(input_path('mols.sdf'))\n"
            "mols = [m for m in supplier if m is not None]\n"
            "isinstance(supplier, Chem.SDMolSupplier)\n"
            "Chem.MolToMolFile(mols[0], prepare_output_path('one.mol'))\n"
            "Draw.MolToFile(mols[0], prepare_output_path('one.png'))\n"
            "d = rdMolDraw2D.MolDraw2DCairo(100, 100)\n"
            "d.DrawMolecule(mols[0]); d.FinishDrawing()\n"
            "d.WriteDrawingText(prepare_output_path('draw.png'))\n"
            "[len(mols), Chem.MolFromMolFile(input_path('one.mol')).GetNumAtoms()]"
        )
        result = _run(world, code)
        assert result == [2, 3], result
        for name in ('mols.sdf', 'one.mol', 'one.png', 'draw.png'):
            assert (world.mine_out / name).stat().st_size > 0, name


def test_a_library_method_can_be_guarded_in_place() -> None:
    from backend.utils.scope_enforcer import enforce
    from backend.utils.scope_native import guard_method
    from backend.utils.scope_policy import ScopeViolation

    class Engine:
        def write(self, frame, path):
            return 'wrote ' + path

        def read(self, path):
            return 'read ' + path

    guard_method(Engine, 'write', 'write', 1)
    guard_method(Engine, 'read', 'read', 0)
    guard_method(Engine, 'read', 'read', 0)  # guarding twice must not stack

    with scoped_roots() as (results, data):
        world = _World(results, data)
        assert Engine().write(None, '/anywhere') == 'wrote /anywhere', 'outside a call it does nothing'
        with enforce(_enforcement(world)):
            assert Engine().write(None, str(world.mine_out / 'ok.parquet')).startswith('wrote')
            for call in (
                lambda: Engine().write(None, str(world.victim_out / 'x')),
                lambda: Engine().read(str(world.victim_file)),
                lambda: Engine().read(path=str(world.victim_file)),
            ):
                try:
                    call()
                except ScopeViolation:
                    continue
                raise AssertionError('the guarded method accepted a path outside the scope')


def test_two_conversations_at_once_each_keep_their_own_scope() -> None:
    from core.tools.python_executor import python_executor

    with scoped_roots() as (results, data):
        world = _World(results, data)
        (world.mine_out / 'mine.txt').write_text('MINE')
        outcomes = {}

        def attacker():
            with scoped_conversation('mine'):
                outcomes['a'] = [
                    python_executor.invoke({'code': f"open({_dynamic(world.victim_file)}).read()"})
                    for _ in range(4)
                ]

        def victim():
            with scoped_conversation('victim'):
                outcomes['v'] = [
                    python_executor.invoke({'code': f"open({_dynamic(world.victim_file)}).read()"})
                    for _ in range(4)
                ]

        threads = [threading.Thread(target=attacker), threading.Thread(target=victim)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert all(_blocked(result) for result in outcomes['a']), outcomes['a']
        assert all('SECRET' in str(result) for result in outcomes['v']), 'the owner must still read its own file'


# --- Ordinary work must still run ----------------------------------------------


def test_ordinary_data_work_still_runs_under_the_check() -> None:
    with scoped_roots() as (results, data):
        world = _World(results, data)
        code = (
            "import pandas as pd, numpy as np, matplotlib.pyplot as plt\n"
            "from pathlib import Path\n"
            "df = pd.read_csv(input_path('cands.csv'))\n"
            "df['n'] = df.smiles.str.len()\n"
            "df.to_csv(prepare_output_path('ranked.csv'), index=False)\n"
            "df.to_excel(prepare_output_path('ranked.xlsx'), index=False)\n"
            "fig, ax = plt.subplots(); ax.bar(df.name, df.n)\n"
            "fig.savefig(prepare_output_path('bar.png'))\n"
            "np.save(prepare_output_path('a.npy'), np.arange(3))\n"
            "folder = ensure_output_dir('tables')\n"
            "(Path(folder) / 'note.txt').write_text('hello')\n"
            "open('plain.txt', 'w').write('via open')\n"
            "sorted(p.name for p in Path(output_root).iterdir())"
        )
        result = _run(world, code)
        assert isinstance(result, (list, str)) and 'ranked.csv' in str(result), result
        assert (world.mine_out / 'tables' / 'note.txt').read_text() == 'hello'
        assert (world.mine_out / 'plain.txt').read_text() == 'via open'
        assert 'ethanol' in (world.mine_out / 'ranked.csv').read_text()
        assert '[scope]' not in str(result), 'ordinary work must not trip the check'


def test_python_runs_in_a_new_thread_with_the_scope_applied() -> None:
    '''The interpreter runs code in a fresh worker thread; the check must still be in force there.'''

    with scoped_roots() as (results, data):
        world = _World(results, data)
        result = _run(world, f"import pandas as pd\npd.read_csv({_dynamic(world.victim_file)})")
        assert _blocked(result)
        result = _run(world, "import asyncio\nasync def go():\n    return 1 + 1\nasyncio.run(go())")
        assert result == 2


def test_no_conversation_means_no_python() -> None:
    from core.tools.python_executor import python_executor

    result = python_executor.invoke({'code': '1 + 1'})
    assert result['error_type'] == 'NoScope'


if __name__ == '__main__':
    from tests.harness import run_module_tests

    run_module_tests(globals())
