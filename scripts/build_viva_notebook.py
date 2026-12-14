"""Build notebooks/viva_demo.ipynb: load the published epoch-5 model and walk through the project live.

Usage:  .venv-inference/bin/python scripts/build_viva_notebook.py
The notebook is written without outputs; run it (or execute it with nbclient) to fill them in.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'notebooks' / 'viva_demo.ipynb'

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip('\n')))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip('\n')))


md(r'''
# Viva demo: s1-style reasoning on Qwen2.5-1.5B

**Team:** Faisal Imran (2023189) · Muhammad Ibrahim (2023447). **Paper:** Muennighoff et al., *s1: Simple test-time scaling* (2025).

[Open in Google Colab](https://colab.research.google.com/github/faisalAI27/Qwen2.5-1.5B-finetune/blob/run2-results-and-viva/notebooks/viva_demo.ipynb)

This notebook loads **our fine-tuned model** from Hugging Face: Qwen2.5-1.5B-Instruct after 5 epochs of LoRA training on s1K. The notebook then walks through the project live, using our own project code. The 17-hour training and evaluation run was done once, on the RTX A2000. Its results are loaded here from `docs/run2/`.

| § | What it shows | Rubric |
|---|---|---|
| 1 | Load the fine-tuned model | C · execution |
| 2 | Architecture, tensor shapes, LoRA parameter count | A · architecture, B · model |
| 3 | One s1K training example → tokens → labels | C · dataset demo, B · preprocessing |
| 4 | The training loss on that example | A · equations, B · loss |
| 5 | **Live question** with budget forcing | C · inference on unseen input |
| 6 | Same thinking, different budgets (the research variable) | B · modification, D · analysis |
| 7 | Wrong answers on held-out MATH-500 questions | D · error analysis |
| 8 | Results of the full evaluation and the paper comparison | D · metrics, comparison, figures |
| 9 | Optional: the untrained base model on the same inputs | D · comparison |
| 10 | Where each step lives in our code | B · code structure |

**How to run:** run the cells from top to bottom.

* **Google Colab:** choose *Runtime → Change runtime type → T4 GPU*. The setup cell fetches our code from GitHub and installs the answer grader. §1 downloads the base model (3.1 GB) and our adapter (295 MB) from Hugging Face.
* **The Mac:** choose the kernel **Python (s1 viva)** (the project's `.venv-inference` environment). The model and adapter are already cached, so no internet is needed. The model writes about 11 tokens per second, so one question with a 1,024-token thinking budget takes about 2 minutes.
''')

md('## 0 · Setup')
code(r'''
import gc, json, math, os, random, sys, textwrap, time, warnings
from pathlib import Path
warnings.filterwarnings('ignore')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

# Our code (src/s1small, scripts/run2) and saved results (docs/run2) live in the project repository.
# On the Mac it is found locally. Anywhere else (e.g. Google Colab) it is cloned from GitHub.
REPO_URL = 'https://github.com/faisalAI27/Qwen2.5-1.5B-finetune.git'
REPO_BRANCH = 'run2-results-and-viva'
NEEDED = ('src/s1small', 'scripts/run2', 'docs/run2/source', 'manifests')


def is_project(path):
    return all((path / part).exists() for part in NEEDED)


CANDIDATES = [Path.cwd(), *Path.cwd().parents, Path.home() / 'Desktop/MAIN/7TH SEMESTER/NLP/NLP_Project',
              Path.cwd() / 'Qwen2.5-1.5B-finetune']
PROJECT = next((p for p in CANDIDATES if is_project(p)), None)
if PROJECT is None:
    import shutil, subprocess
    PROJECT = Path.cwd() / 'Qwen2.5-1.5B-finetune'
    shutil.rmtree(PROJECT, ignore_errors=True)
    print('Cloning our code from GitHub ...')
    clone = subprocess.run(['git', 'clone', '-q', '--depth', '1', '--branch', REPO_BRANCH, REPO_URL, str(PROJECT)])
    if clone.returncode != 0:            # the branch may already be merged into the default branch
        subprocess.run(['git', 'clone', '-q', '--depth', '1', REPO_URL, str(PROJECT)], check=True)
    assert is_project(PROJECT), 'The cloned repository does not contain the Run 2 files'

# The answer grader (math-verify) is the only package a fresh Colab runtime lacks.
import importlib.util, subprocess
if importlib.util.find_spec('math_verify') is None:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'math-verify==0.9.0',
                    'latex2sympy2_extended==1.11.0', 'antlr4-python3-runtime==4.13.2'], check=True)
for path in (PROJECT, PROJECT / 'src'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import torch
import transformers
from packaging.version import Version
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, TextStreamer

# Our published models (Hugging Face, pinned to the exact commits)
ADAPTER_ID = 'ibrahim14072003/Qwen2.5-1.5B-Instruct-s1K-LoRA'      # LoRA adapters; the top-level one is epoch 5
ADAPTER_REVISION = '2b2878fc317918157b3209e205502ae45896622e'
MERGED_ID = 'ibrahim14072003/Qwen2.5-1.5B-Instruct-s1K-merged'     # the same epoch-5 model, adapter already merged
MERGED_REVISION = 'cb54c6fc3b2fef40b0adcbbf97b94c738617974e'
BASE_ID = 'Qwen/Qwen2.5-1.5B-Instruct'                             # the untrained starting point
BASE_REVISION = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
LOCAL_BASE = PROJECT / 'artifacts/base' / BASE_REVISION            # a local copy, if this machine has one
BASE_SOURCE = str(LOCAL_BASE) if (LOCAL_BASE / 'model.safetensors').exists() else BASE_ID

if torch.cuda.is_available():
    DEVICE = 'cuda'
    # BF16 needs an Ampere or newer GPU (RTX A2000, A100, L4). A T4 is older: use FP32 there.
    # FP16 has a much smaller range than BF16; FP32 is safe and the 6.2 GB model fits on a T4.
    DTYPE = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float32
elif torch.backends.mps.is_available():
    DEVICE, DTYPE = 'mps', torch.bfloat16
else:
    DEVICE, DTYPE = 'cpu', torch.float32
torch.manual_seed(42)


def load_causal_lm(source, revision):
    # transformers >= 4.56 calls the argument `dtype`; older versions call it `torch_dtype`.
    name = 'dtype' if Version(transformers.__version__) >= Version('4.56') else 'torch_dtype'
    return AutoModelForCausalLM.from_pretrained(source, revision=revision, **{name: DTYPE})


def wrap(text, width=110):
    return '\n'.join(textwrap.fill(line, width) if line.strip() else '' for line in text.splitlines())


def empty_cache():
    gc.collect()
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
    elif DEVICE == 'mps':
        torch.mps.empty_cache()


print(f'Project folder : {PROJECT}')
gpu = f' ({torch.cuda.get_device_name(0)})' if DEVICE == 'cuda' else ''
print(f'Device, dtype  : {DEVICE}{gpu}, {str(DTYPE).replace("torch.", "")}')
print(f'Versions       : torch {torch.__version__}, transformers {transformers.__version__}, Python {sys.version.split()[0]}')
''')

md(r'''
## 1 · Load our fine-tuned model from Hugging Face

Training produced a **LoRA adapter**: two small matrices $A$ and $B$ for each of the 7 linear layers in each of the 28 decoder layers. That is 196 pairs, 73.9 M numbers, 295 MB. This cell loads the original Qwen2.5-1.5B-Instruct weights, downloads the epoch-5 adapter from our Hugging Face repo, and merges it into every matrix:

$$W = W_0 + \frac{\alpha}{r} B A = W_0 + 2\,BA$$

The merge runs in FP32 and the result is rounded to BF16. That is how our published merged model was made, so both give the same model. With `LOAD = 'merged'` the cell downloads that 3.1 GB merged model instead.
''')
code(r'''
LOAD = 'adapter'      # 'adapter': base weights + our 295 MB adapter, merged here (good for a slow connection)
                      # 'merged' : our 3.1 GB merged model from Hugging Face (same weights)
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

start = time.time()
if LOAD == 'merged':
    tok = AutoTokenizer.from_pretrained(MERGED_ID, revision=MERGED_REVISION)
    model = load_causal_lm(MERGED_ID, MERGED_REVISION)
    LORA_FILE = None
else:
    tok = AutoTokenizer.from_pretrained(BASE_SOURCE, revision=BASE_REVISION)
    model = load_causal_lm(BASE_SOURCE, BASE_REVISION)
    lora_config = json.loads(Path(hf_hub_download(ADAPTER_ID, 'adapter_config.json', revision=ADAPTER_REVISION)).read_text())
    lora = load_file(hf_hub_download(ADAPTER_ID, 'adapter_model.safetensors', revision=ADAPTER_REVISION))
    scale = lora_config['lora_alpha'] / lora_config['r']                     # 128 / 64 = 2
    change = []
    with torch.no_grad():
        for name, module in model.named_modules():
            key = f'base_model.model.{name}.lora_A.weight'
            if key in lora:
                A, B = lora[key].float(), lora[key.replace('lora_A', 'lora_B')].float()
                W0 = module.weight.float()
                delta = scale * (B @ A)                                      # [d_out, r] @ [r, d_in] = [d_out, d_in]
                merged = (W0 + delta).to(torch.bfloat16)                    # W = W0 + (alpha / r) B A, rounded to BF16
                module.weight.copy_(merged.to(module.weight.dtype))          # like the published model
                change.append((delta.norm() / W0.norm()).item())
    LORA_FILE = {'matrices': len(change), 'numbers': sum(v.numel() for v in lora.values()),
                 'example': {k.split('.', 3)[-1]: list(v.shape) for k, v in lora.items() if '.layers.0.self_attn.q_proj.' in k}}
    assert len(change) == 7 * model.config.num_hidden_layers == len(lora) // 2
    del lora
    print(f"Merged the epoch-5 adapter into {len(change)} matrices (r = {lora_config['r']}, alpha = {lora_config['lora_alpha']}, "
          f"targets: {', '.join(sorted(lora_config['target_modules']))}).")
    print(f'The update changes each matrix by {100 * min(change):.1f}-{100 * max(change):.1f}% of its size '
          f'(mean {100 * sum(change) / len(change):.1f}%, Frobenius norm of the update / norm of W0).')
model = model.to(DEVICE).eval()

# The repo's generation_config.json samples (temperature 0.7). Our evaluation was greedy, so switch to greedy.
model.generation_config = GenerationConfig(do_sample=False, repetition_penalty=1.0, bos_token_id=151643,
                                           eos_token_id=[151643, 151645], pad_token_id=151643)

# The two delimiters the model learned. Same checks as scripts/run2/prepare.py.
assert tok.encode('<|im_start|>think\n', add_special_tokens=False) == [151644, 26865, 198]
assert tok.encode('\n<|im_start|>answer\n', add_special_tokens=False) == [198, 151644, 9217, 198]

PARAMS = sum(p.numel() for p in model.parameters())
print(f"Ready in {time.time() - start:.0f} s on {DEVICE}: {'merged model ' + MERGED_ID if LOAD == 'merged' else 'base + epoch-5 adapter ' + ADAPTER_ID}")
print(f'Parameters: {PARAMS:,} ({PARAMS / 1e9:.2f} B); weights take {PARAMS * DTYPE.itemsize / 1e9:.1f} GB')
''')

md(r'''
**Optional check (needs internet, downloads about 1.6 MB).** This cell compares two of our merged matrices with the same matrices in the published merged model. It reads only those bytes from the 3.1 GB file.
''')
code(r'''
import struct, urllib.request
from huggingface_hub import hf_hub_url


def read_range(url, first, last):
    request = urllib.request.Request(url, headers={'Range': f'bytes={first}-{last}'})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


try:
    index = json.loads(Path(hf_hub_download(MERGED_ID, 'model.safetensors.index.json', revision=MERGED_REVISION)).read_text())
    ours = dict(model.named_parameters())
    for name in ('model.layers.0.self_attn.k_proj.weight', 'model.layers.27.self_attn.v_proj.weight'):
        url = hf_hub_url(MERGED_ID, index['weight_map'][name], revision=MERGED_REVISION)
        size = struct.unpack('<Q', read_range(url, 0, 7))[0]           # safetensors: 8-byte header length, JSON header
        info = json.loads(read_range(url, 8, 8 + size - 1))[name]
        first, last = info['data_offsets']
        raw = read_range(url, 8 + size + first, 8 + size + last - 1)
        published = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(info['shape'])
        mine = ours[name].detach().to('cpu', torch.bfloat16)
        same = (mine == published).float().mean().item()
        diff = (mine.float() - published.float()).abs().max().item()
        print(f'{name:<42} {list(published.shape)}  identical values: {same:.4%}  max |difference|: {diff:.2e}')
except Exception as error:
    print('Skipped (no internet?):', type(error).__name__, error)
''')

md(r'''
## 2 · The model: architecture and tensor shapes

Qwen2.5-1.5B is a **decoder-only transformer**. Tokens are embedded, passed through 28 identical decoder layers, normalised with RMSNorm and projected to scores over the 151,936-token vocabulary. The output projection reuses the input embedding matrix (tied embeddings). Each layer applies

$$x \leftarrow x + \mathrm{Attn}(\mathrm{RMSNorm}(x)), \qquad x \leftarrow x + \mathrm{MLP}(\mathrm{RMSNorm}(x)).$$

**Attention.** Each head computes

$$\mathrm{Attn}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V, \qquad d_k = 128,$$

where $M$ is the causal mask: $-\infty$ above the diagonal, so a token cannot see later tokens. RoPE rotates $Q$ and $K$ by position. The model uses **grouped-query attention**: 12 query heads share 2 key/value heads, which makes the key/value cache 6× smaller.

**MLP (SwiGLU):** $\mathrm{MLP}(x) = W_\text{down}\big(\mathrm{SiLU}(W_\text{gate}x) \odot W_\text{up}x\big)$, with an inner width of 8,960.

**LoRA (what we trained).** Every linear layer in every decoder layer gets a low-rank update:

$$W = W_0 + \frac{\alpha}{r} B A, \qquad A \in \mathbb{R}^{r \times d_\text{in}},\; B \in \mathbb{R}^{d_\text{out} \times r},\; r = 64,\; \alpha = 128.$$

$W_0$ stays frozen; only $A$ and $B$ are trained, which adds $r(d_\text{in} + d_\text{out})$ parameters per matrix.
''')
code(r'''
cfg = model.config
rope_theta = getattr(cfg, 'rope_theta', None) or (getattr(cfg, 'rope_parameters', None) or {}).get('rope_theta')
facts = [('Decoder layers', cfg.num_hidden_layers), ('Hidden size d', cfg.hidden_size),
         ('Query heads', cfg.num_attention_heads), ('Key/value heads (GQA)', cfg.num_key_value_heads),
         ('Head size d_k', cfg.hidden_size // cfg.num_attention_heads), ('MLP inner width', cfg.intermediate_size),
         ('Vocabulary size', cfg.vocab_size), ('Max positions', cfg.max_position_embeddings),
         ('RoPE base', int(rope_theta)), ('RMSNorm epsilon', cfg.rms_norm_eps),
         ('Tied input/output embeddings', cfg.tie_word_embeddings)]
for name, value in facts:
    shown = f'{value:,}' if isinstance(value, int) and not isinstance(value, bool) else str(value)
    print(f'{name:<30}{shown:>12}')
print('\nOne decoder layer (all 28 are identical):')
print(model.model.layers[0])
''')
code(r'''
layer = model.model.layers[0]
MATRICES = {'q_proj': layer.self_attn.q_proj, 'k_proj': layer.self_attn.k_proj, 'v_proj': layer.self_attn.v_proj,
            'o_proj': layer.self_attn.o_proj, 'gate_proj': layer.mlp.gate_proj, 'up_proj': layer.mlp.up_proj,
            'down_proj': layer.mlp.down_proj}
R = 64   # LoRA rank used in training (alpha = 128, so the update is scaled by alpha / r = 2)

print(f"{'matrix':<11}{'W0 [out, in]':>15}{'A [r, in]':>14}{'B [out, r]':>14}{'LoRA params':>14}")
per_layer = 0
for name, linear in MATRICES.items():
    d_out, d_in = linear.weight.shape
    n = R * (d_in + d_out)
    per_layer += n
    print(f'{name:<11}{str([d_out, d_in]):>15}{str([R, d_in]):>14}{str([d_out, R]):>14}{n:>14,}')
LORA_TOTAL = per_layer * cfg.num_hidden_layers
print(f'\nPer layer {per_layer:,} × {cfg.num_hidden_layers} layers = {LORA_TOTAL:,} trainable parameters, '
      f'{LORA_TOTAL / PARAMS:.1%} of the model.')
assert LORA_TOTAL == 73_859_072, 'should match the training log'
print('This matches the 73,859,072 trainable parameters reported by the training run.')
if LORA_FILE:
    print(f"The downloaded adapter file holds {LORA_FILE['numbers']:,} numbers in {LORA_FILE['matrices']} A/B pairs; "
          f"layer 0 q_proj: {LORA_FILE['example']}")
    assert LORA_FILE['numbers'] == LORA_TOTAL
''')
code(r'''
# One forward pass, with hooks that record the shape coming out of each block.
text = 'The capital of France is'
ids = tok(text, return_tensors='pt').input_ids.to(DEVICE)
shapes = {}

def record(name):
    def hook(module, inputs, output):
        shapes[name] = tuple((output[0] if isinstance(output, tuple) else output).shape)
    return hook

watch = {'token embeddings': model.model.embed_tokens, 'layer 0: q_proj': layer.self_attn.q_proj,
         'layer 0: k_proj': layer.self_attn.k_proj, 'layer 0: v_proj': layer.self_attn.v_proj,
         'layer 0: attention output': layer.self_attn, 'layer 0: MLP gate': layer.mlp.gate_proj,
         'layer 0: output': layer, 'final RMSNorm': model.model.norm, 'logits (lm_head)': model.lm_head}
handles = [module.register_forward_hook(record(name)) for name, module in watch.items()]
with torch.no_grad():
    logits = model(ids).logits
for handle in handles:
    handle.remove()

T = ids.shape[1]
print(f'Input {text!r} is {T} tokens: {tok.convert_ids_to_tokens(ids[0])}\n')
for name, shape in shapes.items():
    print(f'{name:<28}{str(list(shape)):>22}')
print(f'\nq is split into heads: [1, {T}, 1536] -> [1, 12, {T}, 128]; k and v: [1, {T}, 256] -> [1, 2, {T}, 128].')
print('Each key/value head serves 6 query heads (grouped-query attention).')

probs = logits[0, -1].float().softmax(-1).topk(5)
print('\nMost likely next tokens:')
for p, i in zip(probs.values.tolist(), probs.indices.tolist()):
    print(f'  {tok.decode([i])!r:<12}{p:7.1%}')
''')

md(r'''
## 3 · The data: one s1K example, from text to training labels

s1K has 1,000 hard maths and science questions. Each one comes with a long reasoning trace and a final answer. We removed 4 questions that overlap with MATH-500, our test set, and split the rest into 896 training and 100 development examples.

`make_training_example` in `src/s1small/formatting.py` turns each row into one chat:

* **user:** the question
* **assistant:** `<|im_start|>think` + the reasoning trace + `<|im_start|>answer` + `Answer: …`

Qwen's byte-level BPE tokenizer turns this text into token IDs. The **labels** copy the token IDs, but every prompt token is set to `-100`, so the loss only trains on the assistant's thinking and answer.
''')
code(r'''
import pyarrow.parquet as pq
from s1small.formatting import make_training_example       # our preprocessing code

local = PROJECT / 'data/raw/s1k/data/train-00000-of-00001.parquet'
if not local.exists():
    from huggingface_hub import hf_hub_download
    local = hf_hub_download('simplescaling/s1K', 'data/train-00000-of-00001.parquet', repo_type='dataset',
                            revision='278d72baaa2b887a7e76a70a0ae254a5a45536e4')
rows = pq.read_table(local).to_pylist()
split = json.loads((PROJECT / 'manifests/s1k_eligibility.json').read_text())
print(f"s1K rows: {len(rows)}  ->  train {len(split['train'])}, development {len(split['development'])}, "
      f"removed for overlap with MATH-500 {len(split['exclusions'])}")

# The shortest maths example in the training split keeps the loss cell below fast.
train_rows = [rows[r['source_row']] for r in split['train'] if rows[r['source_row']]['cot_type'] == 'math']
row = min(train_rows, key=lambda r: len(r['question']) + sum(map(len, r['thinking_trajectories'])) + len(r['attempt']))
trace = '\n'.join(row['thinking_trajectories']).strip()
print(f"\nSource: {row['source_type']}   Type: {row['cot_type']}")
print('\nQUESTION\n' + wrap(row['question']))
print('\nREASONING TRACE (first 700 characters of', f'{len(trace):,})\n' + wrap(trace[:700]) + ' …')
print('\nFINAL ATTEMPT\n' + wrap(row['attempt'][-400:]))
''')
code(r'''
example = make_training_example(row, tok, max_length=9216)
input_ids, labels = example['input_ids'], example['labels']
n_prompt, n_total = example['prompt_tokens'], len(input_ids)
n_trained = sum(label != -100 for label in labels)
print(f'Tokens: {n_total:,} in total = {n_prompt} prompt tokens (label -100, not trained) '
      f'+ {n_trained:,} assistant tokens (trained)\n')

text = tok.decode(input_ids)
cut = text.index('<|im_start|>think') + 300
end = text.index('<|im_start|>answer') - 200
print('THE FORMATTED TEXT (middle of the trace cut out)\n' + text[:cut] + '\n   [...]\n' + text[end:])

# Find '<|im_start|>answer\n'. The newline before it can merge with the previous character into one token.
answer_at = next(i for i in range(n_total) if input_ids[i:i + 3] == [151644, 9217, 198])
show = [*range(0, 4), *range(n_prompt - 6, n_prompt + 6), *range(answer_at - 2, answer_at + 5), *range(n_total - 3, n_total)]
print(f"\n{'position':>8}  {'token id':>8}  {'token':<22}{'label'}")
previous = None
for i in show:
    if previous is not None and i != previous + 1:
        print(f"{'...':>8}")
    label = 'masked (-100)' if labels[i] == -100 else f'trained ({labels[i]})'
    print(f'{i:>8}  {input_ids[i]:>8}  {tok.decode([input_ids[i]])!r:<22}{label}')
    previous = i
''')

md(r'''
## 4 · The training objective: masked next-token loss

The model learns to predict each next token of the assistant's reply. Let $S$ be the set of trained positions, the ones whose label is not $-100$. The loss is the mean negative log-likelihood over $S$:

$$\mathcal{L}(\theta) = -\frac{1}{|S|} \sum_{t \in S} \log p_\theta(x_t \mid x_{<t}).$$

Training ran for 5 epochs of 56 updates each. Each update averaged 16 examples (batch 1 × 16 accumulation steps). The optimiser was AdamW with β = (0.9, 0.95) and weight decay 10⁻⁴, at learning rate 10⁻⁴ with 14 warm-up updates and a cosine decay. The cell below runs `causal_loss`, the exact function from `scripts/run2/train.py`. It computes the vocabulary projection in chunks of 128 positions, so the full `[T, 151,936]` logits matrix never sits in memory at once.
''')
code(r'''
import csv
from scripts.run2.train import causal_loss                 # the loss function used in training

ids = torch.tensor([input_ids], device=DEVICE)
lab = torch.tensor([labels], device=DEVICE)
seen = {}

def note_shape(module, inputs, output):      # a forward hook must return None, or it replaces the output
    seen['hidden'] = tuple(output.shape)

hook = model.model.norm.register_forward_hook(note_shape)
with torch.no_grad():
    FT_LOSS = causal_loss(model, ids, lab).item()
hook.remove()

print(f'input_ids {list(ids.shape)} -> model input ids[:, :-1] {[1, ids.shape[1] - 1]} '
      f'-> hidden states {list(seen["hidden"])}')
print(f'targets labels[:, 1:] {[1, lab.shape[1] - 1]}; logits are computed 128 positions at a time: [1, 128, {cfg.vocab_size:,}]')
print(f'\nLoss on this training example: {FT_LOSS:.3f} nats per token (perplexity {math.exp(FT_LOSS):.2f})')

log = list(csv.DictReader(open(PROJECT / 'docs/run2/source/per-epoch.csv')))
print('\nFrom the training run (docs/run2/source/per-epoch.csv):')
print(f"{'epoch':>6}{'train loss':>12}{'dev NLL':>10}")
for r in log:
    print(f"{r['epoch']:>6}{float(r['train_loss']):>12.3f}{float(r['dev_nll']):>10.3f}")
print('The training loss falls every epoch; the dev NLL is lowest at epoch 2 and rises slightly after (mild overfitting).')
''')

md(r'''
## 5 · Live demo: ask the model a new question

**Budget forcing**, the s1 inference method, as implemented in `scripts/run2/inference.py`:

1. Build the prompt: the chat template around the question, then `<|im_start|>think\n`.
2. Generate the thinking greedily, until the model writes `<|im_start|>` (it wants to answer) or the **thinking budget** runs out.
3. **Forced stop:** if the budget runs out, we append `\n<|im_start|>answer\n` ourselves, which makes the model answer now.
4. **Forced extension:** if the model stops by itself but we want more thinking, we drop its stop token and append `\nWait`. This happens once per requested `Wait`.
5. Generate the answer, extract `\boxed{…}` or the `Answer:` line, and check it with `math-verify` (`src/s1small/grading.py`).

The paper also injects the text "Final Answer:" at a forced stop. We inject only the answer delimiter, so the model has to write its answer itself.
''')
code(r'''
from s1small.grading import extract_final_answer, equivalent   # our answer extraction and math-verify grading

EOS, MARKER = (151643, 151645), 151644            # <|endoftext|>, <|im_end|> and <|im_start|>
HEADER = tok.encode('\n<|im_start|>answer\n', add_special_tokens=False)
WAIT = tok.encode('\nWait', add_special_tokens=False)


def generate(context, limit, stream):
    """Greedy decoding (temperature 0, as in the evaluation) until a stop token or `limit` new tokens."""
    ids = torch.tensor([context], device=DEVICE)
    streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True) if stream else None
    with torch.no_grad():
        out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=limit, do_sample=False,
                             eos_token_id=[*EOS, MARKER], pad_token_id=EOS[0], streamer=streamer)
    new = out[0, len(context):].tolist()
    return new, (new[-1] if new and new[-1] in (*EOS, MARKER) else None)


def s1_prompt(question):
    text = tok.apply_chat_template([{'role': 'user', 'content': question}], tokenize=False, add_generation_prompt=True)
    return tok.encode(text + '<|im_start|>think\n', add_special_tokens=False)


def answer_from(context, stop, answer_budget, stream):
    """Close the thinking (forced, unless the model already opened a block) and generate the answer."""
    context = context + ([MARKER] if stop == MARKER else HEADER)
    answer, answer_stop = generate(context, answer_budget, stream)
    body = answer[:-1] if answer_stop is not None else answer
    if stop == MARKER and body[:2] == [9217, 198]:        # the model wrote "answer\n" itself
        body = body[2:]
    text = tok.decode(body, skip_special_tokens=True)
    return text, len(answer), answer_stop is None


def ask(question, think_budget=1024, waits=0, answer_budget=512, gold=None, stream=True):
    start = time.time()
    prompt = s1_prompt(question)
    if stream:
        print(f'THINKING (budget {think_budget:,} tokens)\n' + '-' * 70)
    first, stop = generate(prompt, think_budget, stream)
    context, used, made = prompt + (first[:-1] if stop is not None else first), 0, len(first)
    while stop is not None and used < waits and made < think_budget:
        if stream:
            print('\n[budget forcing] the model tried to stop; appended "Wait"\nWait', end='')
        used += 1
        more, stop = generate(context + WAIT, think_budget - made, stream)
        context, made = context + WAIT + (more[:-1] if stop is not None else more), made + len(more)
    thinking = len(context) - len(prompt) - used * len(WAIT)
    how = ('stopped thinking by itself' if stop == MARKER else
           f'hit the {think_budget:,}-token budget, answer forced' if stop is None else 'ended its turn early, answer forced')
    if stream:
        print(f'\n[{how}]\n\nANSWER\n' + '-' * 70)
    text, answer_tokens, answer_capped = answer_from(context, stop, answer_budget, stream)
    found = extract_final_answer(text)['extracted_answer']
    correct = None if gold is None else equivalent(str(gold), found)['is_correct']
    seconds = time.time() - start
    result = dict(thinking_tokens=thinking, how=how, waits=used, answer_tokens=answer_tokens,
                  answer_capped=answer_capped, answer=found, gold=gold, correct=correct, seconds=round(seconds, 1),
                  prompt=prompt, first_segment=first, answer_text=text,
                  thinking_text=tok.decode(context[len(prompt):], skip_special_tokens=True))
    if stream:
        verdict = '' if gold is None else f"   gold: {gold}  ->  {'CORRECT' if correct else 'WRONG'}"
        print('\n' + '-' * 70)
        print(f'Thinking tokens: {thinking:,} ({how}); Waits used: {used}; answer tokens: {answer_tokens}'
              + (' (answer budget reached)' if answer_capped else ''))
        print(f'Extracted answer: {found}{verdict}')
        print(f'Time: {seconds:.0f} s ({(made + answer_tokens) / seconds:.1f} tokens/s on {DEVICE})')
    return result
''')
md(r'''
**Settings to change during the viva.** Change one value, say what you expect to happen, then re-run the cell.

* `THINK_BUDGET`: how many thinking tokens are allowed before the answer is forced. The full evaluation used 256, 512, 1,024, 2,048 and 8,192.
* `WAITS`: how many times to suppress the end of the thinking with "Wait". E1 = 1, E2 = 2.

The question below is not in s1K or MATH-500. A rectangle with perimeter 46 and area 120 has sides 15 and 8, so its diagonal is 17.
''')
code(r'''
THINK_BUDGET = 1024     # try 256: less thinking, so the answer is forced earlier
WAITS = 0               # try 1: if the model stops by itself, it is made to keep thinking once
ANSWER_BUDGET = 512     # tokens allowed for the final answer

QUESTION = 'A rectangle has a perimeter of 46 cm and an area of 120 cm^2. What is the length of its diagonal, in cm?'
GOLD = '17'             # set to None if you do not know the answer

demo = ask(QUESTION, think_budget=THINK_BUDGET, waits=WAITS, answer_budget=ANSWER_BUDGET, gold=GOLD)
''')
md('**Your own question.** Type any maths question; set `MY_GOLD` if you know the answer.')
code(r'''
MY_QUESTION = 'What is the remainder when 3^47 is divided by 11?'
MY_GOLD = '9'

mine = ask(MY_QUESTION, think_budget=THINK_BUDGET, waits=WAITS, answer_budget=ANSWER_BUDGET, gold=MY_GOLD)
''')

md(r'''
## 6 · The research variable: one thinking trace, different budgets

This is how the evaluation built conditions D256–D2048. It generated the thinking **once** (condition C), cut it at each budget, and forced an answer from each cut. Every budget therefore sees exactly the same reasoning up to its cut. Any difference in the answer comes from the budget alone (a **paired design**). Here we cut the trace from §5 at several budgets and only regenerate the answers.
''')
code(r'''
trace, prompt = demo['first_segment'], demo['prompt']
budgets = [b for b in (32, 64, 128, 256, 512, 1024) if b < len(trace)] + [len(trace)]
print(f"The §5 trace is {len(trace):,} tokens. Question: {QUESTION}\n")
print(f"{'budget':>7}  {'thinking kept':>13}  {'how thinking ended':<30}{'answer':<14}{'correct'}")
for budget in budgets:
    kept = trace[:budget]
    stop = kept[-1] if kept and kept[-1] in (*EOS, MARKER) else None
    context = prompt + (kept[:-1] if stop is not None else kept)
    text, _, _ = answer_from(context, stop, ANSWER_BUDGET, stream=False)
    found = extract_final_answer(text)['extracted_answer']
    ok = equivalent(GOLD, found)['is_correct'] if GOLD else None
    how = 'stopped by itself' if stop == MARKER else 'cut here, answer forced'
    print(f'{budget:>7,}  {len(context) - len(prompt):>13,}  {how:<30}{str(found):<14}{ok}')
print('\nOn all 500 MATH-500 questions, cutting at 256 tokens cost 7.0 points (41.2% -> 34.2%),')
print('while cutting at 1,024 made no difference (41.0%) and saved about 72% of the tokens.')
''')

md(r'''
## 7 · Error analysis: held-out MATH-500 questions

This cell runs a few random **MATH-500 test questions** with a 1,024-token thinking budget, the D1024 setting. That setting scored 41.0% over all 500 questions, so most of these runs should fail, and the failures can be inspected one by one.
''')
code(r'''
from huggingface_hub import hf_hub_download

path = hf_hub_download('HuggingFaceH4/MATH-500', 'test.jsonl', repo_type='dataset',
                       revision='6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be')
math500 = [json.loads(line) for line in open(path)]
frozen = json.loads((PROJECT / 'manifests/math500_questions.json').read_text())
assert {r['unique_id'] for r in math500} == {r['id'] for r in frozen['rows']}, 'not the frozen test set'

N_QUESTIONS = 4
picked = random.Random(3).sample(math500, N_QUESTIONS)
checked = []
for q in picked:
    r = ask(q['problem'], think_budget=1024, answer_budget=ANSWER_BUDGET, gold=q['answer'], stream=False)
    checked.append((q, r))
    print(f"{q['unique_id']:<34} level {q['level']}  thinking {r['thinking_tokens']:>5,}  "
          f"model {str(r['answer'])[:18]:<20} gold {q['answer'][:18]:<20} {'CORRECT' if r['correct'] else 'WRONG'}")
''')
code(r'''
def diagnose(r):
    if r['answer'] is None:
        return 'no final answer at all: the model was still reasoning when the answer budget ran out'
    if 'budget' in r['how']:
        return 'never finished thinking: the answer was forced out of an unfinished chain of reasoning'
    return 'finished thinking but reached a wrong result: a reasoning or calculation error'

wrong = [(q, r) for q, r in checked if not r['correct']]
print(f'{len(wrong)} of {len(checked)} wrong.\n')
for q, r in wrong:
    print('=' * 100)
    print(f"{q['unique_id']}  ({q['subject']}, level {q['level']})")
    print(wrap(q['problem']))
    print(f"\nGold: {q['answer']}   Model: {r['answer']}")
    print(f"Diagnosis: {diagnose(r)}")
    print('\nLast 600 characters of the thinking:\n' + wrap(r['thinking_text'][-600:]))
    print('\nAnswer section (first 400 characters):\n' + wrap(r['answer_text'][:400]))
''')
md(r'''
**What the full evaluation showed** (condition C, natural stopping, 500 questions):

| How the thinking ended | Questions | Accuracy |
|---|---:|---:|
| Stopped by itself | 185 (37%) | **64.9%** |
| Hit the 8,192-token cap | 315 (63%) | 27.3% |
| All | 500 | 41.2% |

126 of the 315 capped outputs never produced an answer at all. When the model finishes its reasoning, it is usually right. Its main weakness is that it **does not stop**: it re-derives and re-checks steps it has already done. Literal repetition loops are rare (3.4%).
''')

md('## 8 · Results of the full evaluation (500 MATH-500 questions, RTX A2000)')
code(r'''
import pandas as pd
from IPython.display import Image, display

NAMES = {'A': 'Base, answer only', 'B': 'Base, step-by-step prompt', 'B2_C': 'Base, s1 format',
         'B2_D1024': 'Base, s1 format, cap 1,024', 'C': 'Fine-tuned, natural (cap 8,192)',
         'D256': 'Fine-tuned, cap 256', 'D512': 'Fine-tuned, cap 512', 'D1024': 'Fine-tuned, cap 1,024',
         'D2048': 'Fine-tuned, cap 2,048', 'E1': 'Fine-tuned, 1 x Wait', 'E2': 'Fine-tuned, 2 x Wait'}


def wilson(k, n, z=1.96):
    p = k / n
    centre, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f'{100 * (centre - half):.1f}-{100 * (centre + half):.1f}'


t1 = pd.read_csv(PROJECT / 'docs/run2/source/table1.csv').set_index('condition')
table = pd.DataFrame({'setup': [NAMES[c] for c in NAMES],
                      'accuracy %': [round(100 * t1.loc[c, 'accuracy'], 1) for c in NAMES],
                      '95% CI': [wilson(t1.loc[c, 'correct'], 500) for c in NAMES],
                      'mean tokens': [int(round(t1.loc[c, 'mean_total_generated_tokens'])) for c in NAMES],
                      'hit thinking cap': [int(t1.loc[c, 'reasoning_cap_hits']) for c in NAMES]}, index=list(NAMES))
display(table)

t2 = pd.read_csv(PROJECT / 'docs/run2/source/table2.csv')
t2 = t2.assign(comparison=t2['condition'] + ' vs ' + t2['reference'],
               **{'difference pp': t2['difference_pp'].round(1),
                  '95% CI (paired bootstrap)': t2['ci_low_pp'].round(1).astype(str) + ' to ' + t2['ci_high_pp'].round(1).astype(str)})
display(t2[['comparison', 'difference pp', '95% CI (paired bootstrap)', 'rescued', 'spoiled']])
''')
code(r'''
for name in ('fig3_accuracy', 'fig4_cost', 'fig2_training'):
    display(Image(filename=str(PROJECT / 'docs/run2/figures' / f'{name}.png'), width=760))
''')
md(r'''
**Comparison with the paper (MATH500 accuracy).**

| Model | Training | MATH500 |
|---|---|---:|
| s1-32B (paper) | full fine-tune of Qwen2.5-32B on s1K, 16 × H100, 26 min | 93.0% |
| s1-32B without budget forcing (paper) | same | 92.6% |
| Qwen2.5-32B-Instruct (paper's base) | none | 84.0% |
| **Ours: s1-style Qwen2.5-1.5B** | LoRA r64, 5 epochs, 1 × RTX A2000, 11.1 h | **41.2%** |
| Ours: base 1.5B in the same s1 format | none | 41.8% |
| Ours: base 1.5B, step-by-step prompt | none | **56.6%** |

At 32B, training on s1K adds 9 points (84.0 → 93.0). At 1.5B it adds nothing measurable when the prompt format is held fixed: −0.6 pp, 95% CI [−5.6, +4.4]. The model learned the *format* of long reasoning, but not *better* reasoning. A small model imitating very long traces mostly learns to keep going. Budget forcing still works as an efficiency tool: a 1,024-token cap gives the same accuracy as the natural run with 72% fewer tokens.
''')

md(r'''
## 9 · Optional: the untrained base model on the same inputs

This section frees the fine-tuned model and loads the original Qwen2.5-1.5B-Instruct. Re-run §1 afterwards to go back to the fine-tuned model.
''')
code(r'''
RUN_BASE_COMPARISON = True

if RUN_BASE_COMPARISON:
    del model
    empty_cache()
    model = load_causal_lm(BASE_SOURCE, BASE_REVISION).to(DEVICE).eval()
    model.generation_config = GenerationConfig(do_sample=False, repetition_penalty=1.0, bos_token_id=151643,
                                               eos_token_id=[151643, 151645], pad_token_id=151643)
    with torch.no_grad():
        base_loss = causal_loss(model, ids, lab).item()
    print(f'Loss on the §4 s1K training example: base {base_loss:.3f}  vs  fine-tuned {FT_LOSS:.3f} '
          f'({1 - FT_LOSS / base_loss:+.0%} change from training)')
    print(f'Perplexity: base {math.exp(base_loss):.2f}  vs  fine-tuned {math.exp(FT_LOSS):.2f}\n')

    # Condition B: the base model with an ordinary step-by-step prompt (56.6% on MATH-500).
    templates = json.loads((PROJECT / 'configs/prompts/baseline_v1.json').read_text())
    messages = [{'role': 'system', 'content': templates['system']},
                {'role': 'user', 'content': QUESTION + '\n\n' + templates['conditions']['B']}]
    prompt_b = tok.encode(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True), add_special_tokens=False)
    print('BASE MODEL, STEP-BY-STEP PROMPT\n' + '-' * 70)
    start = time.time()
    out, _ = generate(prompt_b, 1024, stream=True)
    found = extract_final_answer(tok.decode(out, skip_special_tokens=True))['extracted_answer']
    print('-' * 70)
    print(f"{len(out)} tokens in {time.time() - start:.0f} s. Extracted answer: {found}   gold: {GOLD}  ->  "
          f"{'CORRECT' if equivalent(GOLD, found)['is_correct'] else 'WRONG'}")
''')

md(r'''
## 10 · Where each step lives in our code

| Step | File | Function |
|---|---|---|
| Download and verify s1K, split 896/100, remove 4 overlaps | `scripts/run2/prepare.py` | `prepare` |
| Chat formatting, tokenization, label mask | `src/s1small/formatting.py` | `make_training_example`, `collate_training_examples` |
| Model and LoRA setup (r 64, α 128, all linear layers) | `scripts/run2/train.py` | `model_for` |
| Loss (masked mean NLL, chunked vocabulary projection) | `scripts/run2/train.py` | `causal_loss` |
| Optimiser and learning-rate schedule | `scripts/run2/train.py`, `scripts/run2/common.py` | `optimizer_for`, `lr_factor` |
| Training loop, checkpoints, merge check | `scripts/run2/train.py` | `train_epoch`, `export_epoch` |
| Prompts for every condition | `scripts/run2/inference.py` | `prompt_ids` |
| Budget forcing: cap, forced answer, `Wait` | `scripts/run2/inference.py`, `scripts/run2/common.py` | `output`, `cutoff_trace`, `trace_context` |
| Answer extraction and math-verify grading | `src/s1small/grading.py` | `extract_final_answer`, `equivalent` |
| Tables, paired bootstrap, figures | `scripts/run2/analyze.py` | `analyze` |
| The full pipeline the A2000 ran (stages in order) | `scripts/run2/driver.py` | `Pipeline` |
''')

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                  'language_info': {'name': 'python'}, 'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []}}
OUT.write_text(nbf.writes(nb))
print('wrote', OUT.relative_to(ROOT), len(cells), 'cells')
