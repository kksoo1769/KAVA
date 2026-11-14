"""Synthesis runner for the folder that holds this file (BASE): freeze, prepare, verify, plan, run, export.

Copy it next to the run's config.json. The run executes from its own code copy BASE/frozen-runtime (config
`repo_root` must point there), so the repository can change while the run lasts. Model calls send original data
to the model servers: start a model step only with the user's approval.

Launch detached so the work survives the terminal that started it (one line, absolute paths, <BASE> = this folder):
  <PY> -c "import subprocess,sys; subprocess.Popen([sys.executable,'-u','<BASE>/runner.py',*sys.argv[1:]], cwd='<BASE>', start_new_session=True, stdin=subprocess.DEVNULL, stdout=open('<BASE>/execution.log','a'), stderr=subprocess.STDOUT)" <arguments>

Arguments, in order:
  --freeze                    no model call: copy tools/klava_curation and src/kava into frozen-runtime/.
  --prepare --from F          no model call: prepare-synthesis from the audit run in folder F (absolute; F or F/run).
                              The audit run must be stopped at a batch boundary or finished; it may continue after.
                              Its judgments up to that point are what the diagnosis reads (local copy, minutes).
  --verify-models             live check without original data: every local model server lists its served model,
                              answers a tiny structured-output canary and accepts each role's output schema.
                              Not bound to the run; may be repeated.
  --verify-search             Tavily check (1 credit), bound to the run: only before --plan, never after.
  --plan [--selection F]      collect candidates, quantity recommendation, claim, then stop. Run once; F answers a
                              readiness question reported in run/report.json pending_input.
  --stop-after-batches N      run N synthesis batches, then pause at the boundary (N=1 for the first check).
  (no argument)               run until finished, then export to export/. Refused until a --stop-after-batches run has
                              ended at a batch boundary (run/.first-check-done).
Status: BASE/runner-status.json. awaiting_user with a reason (supervisor/retrospective pause) needs acknowledge-hold
after the user decides; delete run/stop-after-batch.json first if a stop was requested.
"""
import hashlib
import json
import re
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
# Fill in when copying this template (the runner refuses to start while either still holds a <PLACEHOLDER>):
# the repository the code copy is taken from (its .env holds the keys named in KEYS), and the home directory the
# model process gets, on a local disk.
SOURCE = Path('<REPO>')
LOCAL_HOME = Path('<LOCAL_HOME>')
FROZEN = BASE / 'frozen-runtime'
PARTS = ('tools/klava_curation', 'src/kava')
WORK = BASE / 'run'
# Exists after the first bounded check (--stop-after-batches) ended at a batch boundary; until then an unbounded
# run is refused, so the user always sees the first batch before the rest is spent.
FIRST_CHECK = WORK / '.first-check-done'
KEYS = ('TAVILY_API_KEY',)


def save(value):
    value['checked_at'] = datetime.now(timezone.utc).isoformat()
    value['runner_pid'] = os.getpid()
    tmp = BASE / 'runner-status.json.tmp'
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(BASE / 'runner-status.json')


def stop(status, **extra):
    save({'status': status, **extra})
    sys.exit(2)


def digests(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for part in PARTS for p in sorted((root / part).rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}


def freeze():
    if FROZEN.exists():
        stop('already_frozen', next='a frozen run keeps its code; use a new folder for new code')
    check_shared_state(json.loads((BASE / 'config.json').read_text()))
    if json.loads((BASE / 'config.json').read_text()).get('repo_root') != str(FROZEN):
        stop('config_repo_root_must_be_frozen_runtime', expected=str(FROZEN))
    tmp = BASE / '.frozen-runtime.tmp'
    shutil.rmtree(tmp, ignore_errors=True)
    for part in PARTS:
        shutil.copytree(SOURCE / part, tmp / part, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    git = lambda *a: subprocess.run(['git', '-C', str(SOURCE), *a], capture_output=True, text=True).stdout.strip()
    (tmp / 'FROZEN.json').write_text(json.dumps({'source': str(SOURCE), 'frozen_at': datetime.now(timezone.utc).isoformat(),
        'git_head': git('rev-parse', 'HEAD'), 'git_status': git('status', '--porcelain', '--', *PARTS).splitlines(),
        'files': digests(tmp)}, indent=1) + '\n')
    tmp.rename(FROZEN)
    save({'status': 'frozen', 'frozen_runtime': str(FROZEN), 'files': len(digests(FROZEN))})
    sys.exit(0)


def placeholders(value, path=''):
    """Template fields still to be filled (strings holding markers such as "<USER_DECISION>" or "<BASE>")."""
    if isinstance(value, dict):
        return [p for k, v in value.items() for p in placeholders(v, path + '.' + k)]
    if isinstance(value, list):
        return [p for i, v in enumerate(value) for p in placeholders(v, path + '[%d]' % i)]
    return [path.lstrip('.')] if isinstance(value, str) and re.search(r'<[A-Z][A-Z_]*>', value) else []


def check_shared_state(config):
    """Approvals and image claims must be the shared ones, outside this folder; the model registry an existing file outside
    the repository (it names the models; its content is bound into the run at the first model step)."""
    left = placeholders(config)
    if left:
        stop('config_placeholders_left', fields=left, next='fill them from the source run config and the user answers')
    value = config.get('approval_registry')
    if not value or Path(value).resolve().is_relative_to(BASE):
        stop('shared_state_path_required', field='approval_registry', next='set it to the shared state path outside this folder')
    value = config.get('model_registry')
    if not value or not Path(value).is_absolute() or not Path(value).is_file() or Path(value).resolve().is_relative_to(SOURCE):
        stop('model_registry_required', field='model_registry', next='set it to the absolute path of the model registry JSON outside the repository')


def check_frozen():
    check_shared_state(json.loads((BASE / 'config.json').read_text()))
    if not (FROZEN / 'FROZEN.json').exists():
        stop('not_frozen', next='launch with --freeze first')
    if json.loads((BASE / 'config.json').read_text()).get('repo_root') != str(FROZEN):
        stop('config_repo_root_must_be_frozen_runtime', expected=str(FROZEN))
    if json.loads((FROZEN / 'FROZEN.json').read_text())['files'] != digests(FROZEN):
        stop('frozen_runtime_changed', next='the code copy was modified; the run cannot continue on it')


def fresh(path, since):
    """Read a status file only if this invocation wrote it (mtime of a marker on the same volume)."""
    try:
        return json.loads(path.read_text()) if path.stat().st_mtime >= since else {}
    except (OSError, ValueError):
        return {}


# The model process gets LOCAL_HOME as its home, so that its caches and temporary files stay on a local disk instead of
# a network home. The tokenizer cache is copied there (without weights).
WEIGHTS = ('.safetensors', '.bin', '.pt', '.pth', '.gguf', '.onnx', '.msgpack', '.h5')


def local_home():
    real = Path(os.environ['HOME'])
    LOCAL_HOME.mkdir(parents=True, exist_ok=True)
    tokenizer = json.loads((BASE / 'config.json').read_text()).get('tokenizer') or ''
    if tokenizer and not Path(tokenizer).is_dir():
        name = 'models--' + tokenizer.replace('/', '--')
        source, target = real / '.cache/huggingface/hub' / name, LOCAL_HOME / '.cache/huggingface/hub' / name
        if source.is_dir() and not target.exists():
            tmp = target.with_name(name + '.tmp')
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.copytree(source / 'refs', tmp / 'refs')
            for snapshot in (source / 'snapshots').iterdir():
                for path in snapshot.rglob('*'):
                    if path.is_file() and not path.name.endswith(WEIGHTS):
                        dest = tmp / 'snapshots' / snapshot.name / path.relative_to(snapshot)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(path, dest)  # the file, not the blob link; mtime kept for the fingerprints
            tmp.rename(target)
    return str(LOCAL_HOME)


def child_env():
    """Pass only the named keys from the repository .env to the child; values are never printed or logged."""
    # The child must import the frozen copy only: no inherited module search paths.
    env = {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONSAFEPATH', 'PYTHONSTARTUP')}
    path = SOURCE / '.env'
    if any(k not in env for k in KEYS) and path.exists():
        for line in path.read_text().splitlines():
            name, _, value = line.strip().partition('=')
            name = name.strip().removeprefix('export ').strip()
            if name in KEYS and name not in env and value:
                value = value.strip()
                if value[:1] in ('"', "'"):
                    value = value[1:].split(value[0], 1)[0]
                else:
                    value = value.split(' #', 1)[0].strip()  # unquoted inline comment
                env[name] = value
    env['HOME'] = local_home()
    return env


def harness(action, work, *extra):
    return [sys.executable, '-u', '-m', 'tools.klava_curation', action,
            '--config', str(BASE / 'config.json'), '--work', str(work), *extra]


def source_run(args):
    """`--from F`: an audit run folder (F/run) or its run directory; must be absolute and hold a journal."""
    if '--from' not in args or args.index('--from') + 1 >= len(args):
        stop('source_required', next='--prepare --from <absolute path of the audit run folder>')
    given = Path(args[args.index('--from') + 1])
    if not given.is_absolute():
        stop('source_must_be_absolute', given=str(given))
    for candidate in (given / 'run', given):
        if (candidate / 'journal.sqlite').is_file():
            return candidate.resolve()
    stop('source_run_not_found', given=str(given))


if re.search(r'<[A-Z][A-Z_]*>', str(SOURCE) + str(LOCAL_HOME)):
    stop('runner_placeholders_left', fields=['SOURCE', 'LOCAL_HOME'], next='fill them in runner.py')
args = sys.argv[1:]
if '--selection' in args and args.index('--selection') + 1 < len(args):
    position = args.index('--selection') + 1  # the child runs in frozen-runtime/: pass an absolute path
    args[position] = str((BASE / args[position]).resolve()) if not Path(args[position]).is_absolute() else args[position]
if '--freeze' in args:
    freeze()
check_frozen()
if '--prepare' in args:
    if WORK.exists():
        stop('already_prepared_or_partial', next='a failed prepare needs a new folder')
    source = source_run(args)
    code = subprocess.call(harness('prepare-synthesis', WORK, '--from-work', str(source)), cwd=FROZEN, env={k: v for k, v in child_env().items() if k not in KEYS})
    save({'status': 'prepared' if code == 0 else 'prepare_failed', 'exit_code': code, 'source': str(source)})
    sys.exit(code)
if '--verify-search' in args:
    if (WORK / 'journal.sqlite').exists():
        stop('verify_search_after_plan_refused', next='the run is bound to the existing proof; re-verifying would end this path')
    code = subprocess.call([sys.executable, '-u', '-m', 'tools.klava_curation', 'verify-tool-service',
                            '--config', str(BASE / 'config.json'), '--work', str(BASE / 'search-check'),
                            '--adapter', 'web_search_trace', '--query', '통계청 국가통계포털 KOSIS ' + datetime.now().strftime('%Y-%m-%d %H:%M')],
                           cwd=FROZEN, env=child_env())
    save({'status': 'search_verified' if code == 0 else 'search_verification_failed', 'exit_code': code,
          'verification_file': str(BASE / 'search-check/service-verification.json')})
    sys.exit(code)
if '--verify-models' in args:
    code = subprocess.call(harness('verify-models', BASE / 'model-check'), cwd=FROZEN, env=child_env())
    save({'status': 'models_verified' if code == 0 else 'model_verification_failed', 'exit_code': code,
          'verification_file': str(BASE / 'model-check/model-verification.json')})
    sys.exit(code)
planning = '--plan' in args
extra = [a for a in args if a != '--plan']
if not (WORK / 'inventory.sqlite').exists():
    stop('not_prepared', next='launch with --prepare first')
if not planning and not (WORK / 'plan.json').exists():
    stop('plan_required', next='launch with --plan, report the recommendation, then launch without it')
if not planning and (WORK / 'stop-after-batch.json').exists():
    stop('stop_request_present', next='delete run/stop-after-batch.json to resume')
if not planning and not FIRST_CHECK.exists() and '--stop-after-batches' not in args:
    stop('first_check_required', next='launch with --stop-after-batches 1 first and report the result to the user')

marker = WORK / '.runner-started'
marker.write_text(datetime.now(timezone.utc).isoformat() + '\n')
started = marker.stat().st_mtime - 1
action = harness('plan', WORK, *extra) if planning else harness('run', WORK, '--progress-mode', 'batches',
                                                                '--progress-interval', '1800', '--progress-format', 'compact', *extra)
process = subprocess.Popen(action, cwd=FROZEN, env=child_env())
save({'status': 'planning' if planning else 'running', 'model_process_pid': process.pid, 'arguments': args})
code = process.wait()
runtime = fresh(WORK / 'runtime-status.json', started)
report = fresh(WORK / 'report.json', started)
status = report.get('status') or runtime.get('status') or 'runtime_error'
if not planning and '--stop-after-batches' in args and runtime.get('reason') == 'user_requested_batch_boundary':
    FIRST_CHECK.write_text(json.dumps({'at': datetime.now(timezone.utc).isoformat(), 'arguments': args}) + '\n')
if planning:
    save({'status': status, 'exit_code': code, 'plan': str(WORK / 'plan.json'), 'reason': runtime.get('reason'),
          'quantity': str(WORK / 'quantity-recommendation.json'),
          'next': 'report the recommendation (or the pending readiness question) to the user'})
    sys.exit(code)
if code == 0 and status in ('completed', 'quality_hold') and not report.get('next_nodes'):
    save({'status': 'exporting', 'run_exit_code': code})
    export = subprocess.call(harness('export', WORK, '--output', str(BASE / 'export')), cwd=FROZEN, env=child_env())
    save({'status': status if export == 0 else 'export_failed', 'run_exit_code': code, 'export_exit_code': export,
          'training_output': str(BASE / 'export') if export == 0 else None})
    sys.exit(export)
save({'status': status, 'run_exit_code': code, 'reason': runtime.get('reason'),
      'next': 'report to the user; awaiting_user with a reason needs acknowledge-hold after the user decides; '
              'otherwise resume with the same launch (delete run/stop-after-batch.json if present); '
              'export --partial-synthesis to a separate path such as export-partial-<date> exports committed batches'})
sys.exit(code)
