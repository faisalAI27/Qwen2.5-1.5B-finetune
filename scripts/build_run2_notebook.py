"""Build a single portable notebook: embeds code and frozen run-1 assets, never weights."""
import base64
import gzip
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def build():
    files=[*sorted((ROOT/'scripts/run2').glob('*.py')),ROOT/'requirements-run2.txt',ROOT/'requirements-run2-linux.lock',ROOT/'docs/run2_notebook.md']
    files += [ROOT/'src/s1small'/name for name in ('__init__.py','data.py','formatting.py','extraction.py','grading.py','metrics.py')]
    files += [ROOT/name for name in ('configs/sources.json','configs/prompts/baseline_v1.json','configs/budget_protocol_v2.json',
               'manifests/s1k_split.json','manifests/s1k_eligibility.json','manifests/math500_questions.json','manifests/data_provenance.json')]
    payload={str(p.relative_to(ROOT)):base64.b64encode(p.read_bytes()).decode() for p in files}
    payload['scripts/__init__.py']=base64.b64encode(b'"""Embedded run-2 executable modules."""\n').decode()
    packed=gzip.compress(json.dumps(payload,sort_keys=True,separators=(',',':')).encode(),mtime=0)
    encoded=base64.b64encode(packed).decode();checksum=hashlib.sha256(packed).hexdigest()
    cells=[]
    def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(keepends=True)})
    def code(s):cells.append({'cell_type':'code','execution_count':None,'outputs':[],'metadata':{},'source':s.splitlines(keepends=True)})
    md('''# Run 2 · s1-style 5-epoch training and paired MATH-500 evaluation

**One notebook.** It embeds all run-2 code and the frozen run-1 manifests. The pinned Qwen2.5-1.5B-Instruct, s1K and MATH-500 download automatically. No repository clone, Drive ZIP, login or token is needed. Training uses PyTorch; generation uses vLLM 0.11.2.

**Where it runs:** Linux x86_64, either native Ubuntu or **WSL2 Ubuntu on Windows** (vLLM does not run on native Windows). It needs one NVIDIA GPU with BF16 support (Ampere or newer) and at least 12 GB of VRAM, such as an **RTX A2000 12 GB**. You also need at least 60 GB of free disk, at least 16 GB of RAM and internet access.

### One-time setup (in a Linux / WSL2 terminal)

```bash
sudo apt update && sudo apt install -y build-essential curl      # C compiler that vLLM/Triton need
curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env
uv venv --python 3.12 --seed ~/s1-kernel                          # Python 3.12 with headers and venv support
~/s1-kernel/bin/pip install jupyterlab
~/s1-kernel/bin/jupyter lab --notebook-dir ~                      # open the printed http://localhost:8888 link
```

- **Driver:** `nvidia-smi` must report driver **570 or newer** (the pins use CUDA 12.8). On WSL2, update the *Windows* NVIDIA driver. Do not install a Linux driver inside WSL.
- **WSL2:** copy this notebook into your Linux home folder (for example `\\\\wsl$\\Ubuntu\\home\\<you>`), not `C:\\` / `/mnt/c`. Make sure the Windows drive that holds WSL has 60 GB or more free.

### Run

1. Leave the first code cell as it is. Its defaults run the full 5-epoch, 500-question experiment with LoRA, which is the right setting for an A2000.
2. Choose **Run → Run All Cells**. The preflight cell stops early with a clear message if something is missing.
3. Keep the PC **on and awake**: disable sleep and pause automatic restarts or Windows Update. Keep the Jupyter terminal open. Closing the browser tab is fine. Re-open the notebook and **Run All** again to reconnect; it resumes and never restarts finished work.
4. When the last cell prints `RUN COMPLETE`, bring back **`results.zip`** and **`results.zip.sha256`** from the folder it prints.

### Expected time on an RTX A2000 12 GB (estimate, not a measurement)

| Stage | Time |
|---|---|
| Environment install, downloads, memory and vLLM probes | ~0.5 h |
| Training: 5 epochs = 280 updates over 25.3 M tokens | **~8.5 h** (6.5–11 h) |
| Per-epoch dev NLL, merge/export, 100-question dev generation (×5) | ~1.5–2 h |
| MATH-500: 11 conditions × 500 questions | ~3.5 h (2.5–6 h) |
| Grading, bootstrap analysis, ZIP | ~0.3 h |
| **Total** | **≈ 15 h (plan for 11–20 h)** |

The monitor cell prints live progress and a training ETA every 10 minutes, so the real figure will be clear within the first hour. The same run would take roughly 4 h on an RTX 4090.

The driver runs independently of the browser and logs to disk. Read the assumptions shown by the preflight cell before comparing with run 1. CUDA execution has not been tested before this run; the early stages are the real GPU check, and they fail fast.
''')
    code('''from pathlib import Path
import os, platform, sys
assert platform.system() == 'Linux', 'This notebook needs Linux: native Ubuntu or WSL2 Ubuntu on Windows. See the setup steps above.'
SEED = 42
PILOT = False             # False = the real 5-epoch / 500-question run. True = optional ~1 h smoke test
                          # (3 updates; it normally stops at the format gate, by design, before MATH-500)
TRAIN_MODE = 'lora'       # A2000 12 GB: full fine-tuning needs ~25 GB VRAM, so LoRA r64 is the fit.
                          # 'auto' probes full first, then LoRA; 'full' only on a >= 40 GB GPU
MAX_NUM_SEQS = 64         # vLLM concurrency; OOM fallback to 32/16 replays all inference
GPU_MEMORY_UTILIZATION = 0.85   # vLLM share of VRAM; use 0.80 if a display/browser holds GPU memory
EVAL_ALL_EPOCHS = False   # True adds a descriptive epoch 1-4 MATH curve: about +4 h on an A2000
HOURLY_PRICE = None       # optional cost per hour (e.g. electricity) for the cost table; None = not reported
RUN_NAME = None           # optional unique name; needed to change any setting after a run started
WORKSPACE = Path(os.environ.get('S1_WORKSPACE', Path.home() / 's1-run2'))   # Linux disk with >= 60 GB free
ROOT = WORKSPACE / (RUN_NAME or f"s1-run2-seed{SEED}-{'pilot' if PILOT else 'full'}")
PARAMETERS = dict(SEED=SEED, PILOT=PILOT, TRAIN_MODE=TRAIN_MODE, MAX_NUM_SEQS=MAX_NUM_SEQS,
                  GPU_MEMORY_UTILIZATION=GPU_MEMORY_UTILIZATION, EVAL_ALL_EPOCHS=EVAL_ALL_EPOCHS, HOURLY_PRICE=HOURLY_PRICE)
assert isinstance(SEED, int) and 0 <= SEED < 2**32
assert isinstance(PILOT, bool) and isinstance(EVAL_ALL_EPOCHS, bool)
assert TRAIN_MODE in ('auto','full','lora') and MAX_NUM_SEQS in (16,32,64)
assert isinstance(GPU_MEMORY_UTILIZATION, float) and 0.70 <= GPU_MEMORY_UTILIZATION <= 0.90
assert HOURLY_PRICE is None or HOURLY_PRICE >= 0
assert ROOT.parent == WORKSPACE and ROOT.name not in ('', '.', '..')
print('Isolated run directory:', ROOT, '\\nParameters:', PARAMETERS)
''')
    md('''## 1 · Unpack the embedded, checksummed workflow

Only these embedded files are used. Existing files and configurations must match byte for byte. Changing PILOT creates a fresh default directory. Any other changed setting needs a new RUN_NAME.
''')
    code(f'''import base64, gzip, hashlib, json, os, sys
PAYLOAD_B64 = {encoded!r}
PAYLOAD_SHA256 = {checksum!r}
packed = base64.b64decode(PAYLOAD_B64)
assert hashlib.sha256(packed).hexdigest() == PAYLOAD_SHA256
payload = json.loads(gzip.decompress(packed))
files = {{name: base64.b64decode(content) for name, content in payload.items()}}
manifest = {{name: hashlib.sha256(content).hexdigest() for name, content in files.items()}}
def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
identity = hashlib.sha256(canonical({{'parameters': PARAMETERS, 'payload': manifest}})).hexdigest()
ROOT.mkdir(parents=True, exist_ok=True)
if (ROOT / 'config.json').exists():
    assert json.loads((ROOT / 'config.json').read_text())['identity'] == identity, 'Config/code changed: choose a fresh RUN_NAME'
elif any(ROOT.iterdir()):
    raise RuntimeError('Refusing a nonempty directory without a run-2 identity; choose another RUN_NAME')
for name, content in files.items():
    path = ROOT / name
    assert not Path(name).is_absolute() and '..' not in Path(name).parts
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_bytes() == content, f'Changed payload file: {{name}}; use a fresh RUN_NAME'
    else:
        path.write_bytes(content)
for name, value in [('payload_manifest.json', manifest), ('config.json', {{'identity': identity, 'parameters': PARAMETERS}})]:
    path = ROOT / name
    if not path.exists(): path.write_text(json.dumps(value, indent=2) + '\\n')
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.run2.package import package
print(f'Embedded workflow verified: {{len(files)}} files. Identity: {{identity}}')
''')
    md('''## 2 · Preflight on this PC, and the paper comparison

This cell checks everything that commonly breaks on a local PC before the 15-minute install starts: Linux and Python 3.12, a C compiler, Python headers and venv support, the NVIDIA driver version, VRAM and free VRAM, disk, RAM and internet. The run needs at least 60 GB of free disk; LoRA mode uses about 40 GB. Auto mode changes only the training method, based on the memory probe, never on benchmark scores. Full package versions are saved again after the pinned environment is installed.
''')
    code('''import fcntl, importlib.metadata, shutil, subprocess, sysconfig, tempfile, urllib.request
from IPython.display import display, Markdown
from scripts.run2.common import atomic
def pipeline_running():
    with (ROOT / '.pipeline.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(lock, fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True
problems, warnings = [], []
def check(ok, message, hard=True):
    if not ok: (problems if hard else warnings).append(message)
try:
    # A resumed run may legitimately be using disk and GPU memory already.
    first_launch = not (ROOT / 'stages/preflight.json').exists() and not pipeline_running()
    wsl = 'microsoft' in platform.release().lower()
    check(platform.machine() == 'x86_64', 'Use an x86_64 Linux PC (the dependency lock is for x86_64).')
    check(sys.version_info[:2] == (3, 12), f'This kernel is Python {platform.python_version()}; choose the Python 3.12 kernel from the setup steps.')
    check(shutil.which('gcc') or shutil.which('cc'), 'No C compiler found (vLLM/Triton compile kernels): sudo apt install -y build-essential')
    check(Path(sysconfig.get_paths()['include'], 'Python.h').exists(),
          'Python headers missing (Triton needs them): use the uv Python 3.12 from the setup, or sudo apt install -y python3.12-dev')
    if first_launch:
        with tempfile.TemporaryDirectory() as scratch:   # the driver creates the pinned environment this way
            venv_ok = subprocess.run([sys.executable, '-m', 'venv', scratch + '/v'], capture_output=True).returncode == 0
        check(venv_ok, 'Python cannot create a venv: use the uv Python 3.12 from the setup, or sudo apt install -y python3.12-venv')
    if wsl:
        check(not str(ROOT.resolve()).startswith('/mnt/'),
              'On WSL2 keep WORKSPACE inside Linux (default ~/s1-run2), not on /mnt/c: Windows-drive I/O is slow and file locks are unreliable.')
    free = shutil.disk_usage(ROOT).free
    print('Run directory:', ROOT, '| free disk:', round(free / 1e9, 1), 'GB | WSL2:', wsl)
    if first_launch: check(free >= 60e9, f'Need at least 60 GB free disk for {ROOT}; found {free / 1e9:.1f} GB.')
    ram = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
    check(ram >= 14e9, f'Only {ram / 1e9:.1f} GB RAM visible; 16 GB or more is recommended'
          + (' (raise memory= in %UserProfile%\\\\.wslconfig)' if wsl else '') + '.', hard=False)
    if not shutil.which('nvidia-smi'):
        problems.append('nvidia-smi not found: install the NVIDIA driver (on WSL2, in Windows, not inside Linux).')
    else:
        print(subprocess.check_output(['nvidia-smi'], text=True))
        gpus = [[v.strip() for v in row.split(',')] for row in subprocess.check_output(
            ['nvidia-smi', '--query-gpu=name,memory.total,memory.used,driver_version', '--format=csv,noheader,nounits'],
            text=True).strip().splitlines()]
        chosen = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        check(len(gpus) == 1 or chosen, f'{len(gpus)} GPUs found; add os.environ["CUDA_VISIBLE_DEVICES"] = "<A2000 index>" to the first cell.')
        name, total, used, driver = gpus[int(chosen) if chosen.isdigit() and int(chosen) < len(gpus) else 0]
        total, used = float(total), float(used)
        print(f'GPU: {name} | {total:.0f} MiB total, {used:.0f} MiB in use | driver {driver}')
        check(int(driver.split('.')[0]) >= 570, f'NVIDIA driver {driver} is too old for the pinned CUDA 12.8 PyTorch/vLLM; install 570 or newer'
              + (' in Windows.' if wsl else ' (e.g. sudo ubuntu-drivers install, then reboot).'))
        check(total >= 7500, f'{name} has {total:.0f} MiB; the run needs about 8 GB to train and more for vLLM. Use a 12 GB GPU.')
        check(total >= 11000, f'{name} has {total:.0f} MiB (<11 GB): training may fit, but generation will be slow.', hard=False)
        need = GPU_MEMORY_UTILIZATION * total + 400   # vLLM's own CUDA context needs room as well
        check(total - used >= need, f'{used:.0f} MiB of GPU memory is already in use (display, browser, other notebooks); vLLM needs about '
              f'{need:.0f} MiB free at GPU_MEMORY_UTILIZATION={GPU_MEMORY_UTILIZATION}. Close GPU programs, or set 0.80 in the first cell.',
              hard=first_launch)
    for url in ('https://huggingface.co','https://pypi.org/simple/'):
        with urllib.request.urlopen(url, timeout=30) as response: print('Internet:', url, response.status)
    for message in warnings: print('WARNING:', message)
    assert not problems, 'Fix before launching:\\n- ' + '\\n- '.join(problems)
    print('Preflight passed.')
    print('Notebook-kernel packages (dedicated training environment follows):')
    print(json.dumps(dict(sorted((d.metadata['Name'],d.version) for d in importlib.metadata.distributions() if d.metadata.get('Name'))), indent=2))
    print('Pinned training/inference packages:')
    print((ROOT / 'requirements-run2-linux.lock').read_text())
except BaseException as error:
    atomic(ROOT / 'status.json', {'state':'preflight_failed', 'error':repr(error), 'identity':identity})
    package(ROOT)
    raise
notes = (ROOT / 'docs/run2_notebook.md').read_text()
display(Markdown(notes[notes.index('## Paper verification'):]))
''')
    md('''## 3 · Launch or resume the background pipeline

Stages: pinned environment → exact data audit → disposable LoRA memory probe → **vLLM capacity probe on the base model, before any training** → for each epoch: train, export, dev NLL and 100-question dev check → base and adapted MATH-500 inference → optional descriptive curve → frozen grader → bootstrap tables and figures → ZIP.

The **primary model is fixed at epoch 5**. Every epoch is measured on all 100 held-out dev questions. Only the primary epoch must emit the learned `<|im_start|>answer` delimiter at least once before MATH-500 opens; earlier epochs are recorded and training continues. There is no test-based checkpoint selection. LoRA r64 covers all decoder linear layers with a BF16 base and LR 1e-4; full mode uses LR 1e-5. Both use five epochs, batch 16, AdamW (.9, .95), weight decay 1e-4, 14 warmup updates, then cosine decay.

Re-running the launch cell attaches to an active process or resumes a stopped one. Do not launch a second notebook with changed settings into the same directory. A later OOM archives the entire evaluation attempt and replays dev and test inference at lower concurrency, keeping the trained checkpoints, so batch settings are never mixed.
''')
    code('''# Format gate. Normally leave OVERRIDE_REASON as None.
# If the epoch-5 model never emits the learned answer delimiter on any of the 100 dev questions,
# the run stops before MATH-500 and keeps all training. To evaluate that model anyway, write a short
# reason here and Run All again: the override is saved in the ZIP and flagged in the dev metrics.
OVERRIDE_REASON = None
override = ROOT / 'format_gate_override.json'
if override.exists():
    print('Format-gate override recorded earlier (kept unchanged):', override.read_text())
elif OVERRIDE_REASON:
    import time
    atomic(override, {'reason': str(OVERRIDE_REASON), 'created_at': time.time()})
    print('Format-gate override recorded:', override)
else:
    print('Format gate active (normal).')
''')
    code('''import time
from scripts.run2.common import assert_identity
assert_identity(ROOT)
if pipeline_running():
    print('Attached to existing background pipeline.')
elif (ROOT / 'status.json').exists() and json.loads((ROOT / 'status.json').read_text()).get('state') == 'complete':
    print('This run is complete; outputs will be displayed below.')
else:
    env = os.environ.copy()
    env.update(PYTHONPATH=str(ROOT / 'src') + os.pathsep + str(ROOT), MPLBACKEND='Agg')
    atomic(ROOT / 'status.json', {'state':'launching', 'identity':identity, 'started_at':time.time()})
    (ROOT / 'logs').mkdir(exist_ok=True)
    try:
        with (ROOT / 'logs/driver.log').open('ab', buffering=0) as log:
            process = subprocess.Popen([sys.executable, '-m', 'scripts.run2.driver', str(ROOT)],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True)
        print('Background PID:', process.pid)
        time.sleep(2)
    except BaseException:
        package(ROOT)
        raise
print('Status:', ROOT / 'status.json')
print('Driver log:', ROOT / 'logs/driver.log')
''')
    md('''## 4 · Live progress, final analysis and download

This cell waits while the independent driver runs. It prints newly written log lines and, every 10 minutes, a one-line progress summary with the training ETA. You can interrupt this **monitor cell** without stopping the background job; re-run it to reconnect. Its `finally` block creates a current snapshot ZIP, and the driver also packages automatically on success or failure. Only `state: complete` means a finished result; a partial or failure ZIP is diagnostic evidence, but bring it back anyway if something went wrong.
''')
    code('''import time
from IPython.display import FileLink, Image
def progress():
    """One-line progress and ETA from files the driver writes; read-only."""
    try:
        params = json.loads((ROOT / 'config.json').read_text())['parameters']
        status = json.loads((ROOT / 'status.json').read_text()) if (ROOT / 'status.json').exists() else {}
        parts = [time.strftime('%H:%M') + ' stage: ' + str(status.get('stage', status.get('state', '?')))]
        steps, total = [], 3 if params['PILOT'] else 280
        for epoch in range(1, 6):
            attempts = sorted((ROOT / 'logs').glob(f'train-epoch-{epoch}-*.jsonl'))
            for text in attempts[-1].read_text(errors='replace').splitlines() if attempts else []:
                try: steps.append(json.loads(text))
                except json.JSONDecodeError: pass
        if steps:
            recent = [s['seconds'] for s in steps[-56:]]
            per, left = sum(recent) / len(recent), total - len(steps)
            parts.append(f'training {len(steps)}/{total} updates at {per:.0f} s/update'
                         + (f', ~{left * per / 3600:.1f} h of training left' if left > 0 else ', training done'))
        n = 20 if params['PILOT'] else 500
        for path in sorted((ROOT / 'outputs').glob('*.jsonl')):
            expected = 100 if path.stem.startswith('dev-') else {'base': 4 * n, 'adapted': 7 * n}.get(path.stem, 2 * n)
            with path.open('rb') as stream: parts.append(f'{path.stem} {sum(1 for _ in stream)}/{expected} outputs')
        print('PROGRESS · ' + ' | '.join(parts), flush=True)
    except Exception as error:
        print('(progress summary unavailable:', repr(error), ')', flush=True)
log_offsets, last_summary = {}, 0.
try:
    while True:
        status = json.loads((ROOT / 'status.json').read_text()) if (ROOT / 'status.json').exists() else {}
        logs = [ROOT / 'logs/driver.log']
        events = ROOT / 'logs/stage-events.jsonl'
        if events.exists():
            lines = events.read_text(errors='replace').splitlines()
            for line in reversed(lines):
                try: event = json.loads(line)
                except json.JSONDecodeError: continue
                if event.get('event') == 'start':
                    logs.append(ROOT / event['log']); break
        for log in logs:
            if not log.exists(): continue
            with log.open('r', errors='replace') as stream:
                stream.seek(log_offsets.get(str(log), 0))
                text = stream.read(); log_offsets[str(log)] = stream.tell()
            if text: print(text, end='', flush=True)
        if time.time() - last_summary >= 600:
            progress(); last_summary = time.time()
        if not pipeline_running():
            print('Final/current status:', json.dumps(status, indent=2))
            break
        time.sleep(15)
finally:
    package(ROOT)
    status = json.loads((ROOT / 'status.json').read_text())
    summary = ROOT / 'analysis/time-cost-energy.json'
    if summary.exists(): print(summary.read_text())
    for filename in ('table1.csv','table2.csv','per-epoch.csv','descriptive-math-epoch-curve.csv'):
        path = ROOT / 'analysis' / filename
        if path.exists():
            print('\\n' + filename + '\\n' + path.read_text())
    for filename in ('figure1-accuracy-cost.png','figure2-paired-transitions.png','per-epoch.png','descriptive-math-epoch-curve.png'):
        path = ROOT / 'analysis' / filename
        if path.exists(): display(Image(filename=str(path)))
    for filename in ('results.zip', 'results.zip.sha256'):   # clickable only when inside Jupyter's folder
        if (ROOT / filename).resolve().is_relative_to(Path.cwd().resolve()):
            display(FileLink(os.path.relpath(ROOT / filename, Path.cwd())))
    print('=' * 78)
    if status.get('state') == 'complete':
        print('RUN COMPLETE. Bring back these two files:')
    else:
        print(f"Run state: {status.get('state')}. This ZIP is diagnostic, not a finished benchmark.",
              '\\nIf the job is still running, re-run this cell later. If it failed, bring back these two files:')
    print('   ', ROOT / 'results.zip'); print('   ', ROOT / 'results.zip.sha256')
    print('=' * 78)
''')
    nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3 (Linux GPU)','language':'python','name':'python3'},
        'language_info':{'name':'python','version':'3.12'},'run2_payload_sha256':checksum},'nbformat':4,'nbformat_minor':5}
    for i,c in enumerate(cells):c['id']=f'run2-{i:02d}'
    out=ROOT/'notebooks/run2_s1_training_evaluation.ipynb';out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n')
    print(json.dumps({'notebook':str(out),'bytes':out.stat().st_size,'payload_files':len(files)+1,'payload_sha256':checksum}))
    return out

if __name__=='__main__':build()
