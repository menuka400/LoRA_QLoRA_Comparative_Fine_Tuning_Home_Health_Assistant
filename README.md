# MedGuide-FT: LoRA vs QLoRA Comparative Fine-Tuning — Home Health Assistant

<p align="center">
  <a href="https://youtu.be/GCIZ5NlJwhY?si=mgQZyJrQ_tvG74cD">
    <img src="assets/video_thumbnail.jpeg" alt="Watch the video: LoRA vs QLoRA on a free Colab GPU" width="100%">
  </a>
  <br>
  <b>▶ Watch the video walkthrough on YouTube</b>
</p>

A comparative fine-tuning project demonstrating **LoRA** and **QLoRA** on two different open-source LLMs, applied to a synthetically generated home-health Q&A dataset. Dataset generation runs **locally** via Groq's API; fine-tuning, the before/after evaluation, and the live demo server run on **Google Colab's free tier (T4 GPU)**. A browser-based **side-by-side chat UI** (`index.html`) lets you ask both fine-tuned models the same question and compare answers live.

## How it works

![How it works: LoRA vs QLoRA fine-tuning flow chart](assets/Flow_Chart.jpg)

## What this project demonstrates

- Generating a custom instruction-tuning dataset from scratch using an LLM (Groq's `llama-3.1-8b-instant`), run locally
- Fine-tuning with **LoRA** (full-precision base weights) on a 3B model, run on Colab
- Fine-tuning with **QLoRA** (4-bit quantized base weights) on a 7B model, run on Colab
- Fitting both fine-tuning runs within **free-tier Colab hardware** (16GB T4 GPU)
- Structured before/after evaluation comparing base vs. fine-tuned model outputs
- A **live side-by-side demo**: a Colab-hosted server exposed through ngrok, plus a standalone `index.html` front end
- Practical, hands-on debugging of real dependency/version issues encountered along the way

## Project structure

```
├── generate_dataset.py          # Dataset generator — run LOCALLY (Groq API)
├── LoRA_QLoRA_Comparative_Fine_Tuning_Home_Health_Assistant.ipynb
│                                 # Run in GOOGLE COLAB — LoRA training,
│                                 # QLoRA training, before/after comparison,
│                                 # and the demo server cell, as separate
│                                 # sections within one notebook
├── index.html                   # Side-by-side chat UI (open in any browser)
├── assets/
│   ├── video_thumbnail.jpeg     # Thumbnail linking to the YouTube video
│   ├── Flow_Chart.jpg           # Pipeline overview graphic
│   ├── detail_report.jpg        # LoRA vs QLoRA results graphic
│   └── outputs.jpg              # Before/after answers graphic
├── dataset/
│   ├── raw_all.jsonl             # All generated Q&A pairs (flat format, for review)
│   ├── train.jsonl               # Training split (chat-message format)
│   └── val.jsonl                 # Validation split (chat-message format)
└── README.md
```

This project uses two environments plus a browser front end:

- **`generate_dataset.py` runs locally** (not in Colab) — it calls the Groq API to synthetically generate the Q&A dataset, using a local `.env` file for the API key. The output (`train.jsonl` / `val.jsonl`) is then uploaded to Google Drive for the next stage.
- **The `.ipynb` notebook runs in Google Colab** — it handles LoRA fine-tuning, QLoRA fine-tuning, the before/after comparison, and the demo server, all as separate sections in one notebook, using the dataset files from Drive. Model adapters and comparison results are saved back to Drive so the notebook can be resumed across separate Colab runtimes.
- **`index.html` runs in your browser** — it talks to the Colab server over an ngrok URL. No build step, no dependencies.

## Models used

| | Base Model | Technique | Precision |
|---|---|---|---|
| Notebook section: LoRA fine-tuning | `Qwen/Qwen2.5-3B-Instruct` | LoRA | bf16 |
| Notebook section: QLoRA fine-tuning | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | QLoRA | 4-bit (nf4, double quant, bf16 compute) |

Two different model sizes were deliberately chosen to reflect a real constraint: full-precision LoRA on a 7B model doesn't reliably fit on a free-tier T4 (16GB VRAM), while 4-bit QLoRA does. Pairing a smaller model with LoRA and a larger model with QLoRA demonstrates both techniques within the same hardware budget.

## Dataset

### Generation approach

The dataset was synthetically generated using `llama-3.1-8b-instant` via the Groq API. A Python script (`generate_dataset.py`) prompted the model to produce Q&A pairs across 15 common everyday-illness topics (fever, cough, headache, sore throat, mild digestive issues, etc.), with an instruction to keep answers at a **general home-care level** — no specific drug names or dosages, and a consistent recommendation to see a doctor for severe or persistent symptoms.

Key design choices:
- **Batched generation** (small batches per API call) with a running deduplication check, to stay under Groq's free-tier rate limits and avoid repetitive questions
- **Incremental saving** to disk during generation, so a long-running batch job survives interruptions
- Each entry saved directly in **chat-message JSONL format**, ready for `SFTTrainer`/PEFT without extra conversion

### Dataset stats

The dataset was generated in **two runs**. The first run used a lower `CALLS_PER_TOPIC` setting and produced only **248 unique pairs** after deduplication — too small to be a meaningful training set for the showcase goal. The generator script supports resuming (it loads any existing `raw_all.jsonl` and skips regenerating duplicate questions), so a second run was done with a higher `CALLS_PER_TOPIC`, topping the dataset up to **550 total unique pairs** without discarding or regenerating the first run's data.

| | Count |
|---|---|
| First run (initial attempt) | 248 unique pairs |
| Second run (topped up, resumed from first) | 550 unique pairs (final) |
| Training set (`train.jsonl`) | 495 |
| Validation set (`val.jsonl`) | 55 |
| Split ratio | 90 / 10 |

### Format

Each record follows the chat-message structure used by `trl`'s `SFTTrainer`:

```json
{
  "messages": [
    {"role": "system", "content": "You are a helpful home-health assistant..."},
    {"role": "user", "content": "What should I do to care for a minor cut on an adult's face?"},
    {"role": "assistant", "content": "To care for a minor cut..."}
  ]
}
```

## Training configuration

Both runs share the same LoRA adapter hyperparameters, so the comparison is fair on the adapter side. The batch settings differ because the 7B model needs more memory headroom, but the **effective batch size is 16 in both cases**.

| Parameter | LoRA (Qwen2.5-3B) | QLoRA (DeepSeek-R1-Distill-7B) |
|---|---|---|
| LoRA rank (r) | 16 | 16 |
| LoRA alpha | 32 | 32 |
| LoRA dropout | 0.05 | 0.05 |
| Target modules | q, k, v, o, gate, up, down proj (all linear layers) | same |
| Learning rate | 2e-4 | 2e-4 |
| LR scheduler | Cosine, 5% warmup | Cosine, 5% warmup |
| Epochs | 3 | 3 |
| Max sequence length | 1024 | 1024 |
| Per-device batch size | 2 | 1 |
| Gradient accumulation | 8 | 16 |
| Effective batch size | 16 | 16 |
| Eval / save / logging steps | 50 / 50 / 10 | 50 / 50 / 10 |
| Early stopping | — | Enabled (patience 3 eval rounds), `load_best_model_at_end=True` on `eval_loss` |
| Gradient checkpointing | Yes | Yes (plus `prepare_model_for_kbit_training`) |

Early stopping was configured for the QLoRA run as a safeguard; with only 93 total steps and eval every 50, training ran to completion without triggering it.

## Results

### Training metrics

| Metric | LoRA (Qwen2.5-3B) | QLoRA (DeepSeek-R1-Distill-7B) |
|---|---|---|
| Final training loss | 0.448 | 0.679 |
| Final validation loss | 0.528 | 0.788 |
| Mean token accuracy | **83.7%** | 79.7% |
| Total training steps | 93 | 93 |
| Training time (Colab free T4) | ~50 minutes | ~1 hour 45 minutes |
| Trainable parameters | 29.9M (0.96% of 3.1B) | 40.4M (0.53% of 7.66B) |

![Detailed results: LoRA vs QLoRA training metrics](assets/detail%20report.jpg)

**Interpretation:** The LoRA run on the smaller, full-precision model achieved lower loss and higher token accuracy, and trained roughly 2x faster. This reflects a real, expected trade-off: QLoRA's 4-bit quantization introduces some precision loss, and the 7B reasoning model had a larger behavioral gap to close (see below) — but QLoRA is what made fine-tuning a 7B model possible on free-tier hardware at all, which the LoRA approach could not do at that model size.

### Before / after: qualitative comparison

The most informative result isn't the loss numbers — it's what visibly changed in the model's actual answers.

![Before and after: base model vs fine-tuned answers for LoRA and QLoRA](assets/outputs.jpg)

#### LoRA (Qwen2.5-3B): style and safety-compliance shift

The base model tends toward long, numbered-list answers, and in several cases **named specific over-the-counter drugs** (e.g. "acetaminophen (Tylenol) or ibuprofen (Advil)") despite the system prompt explicitly instructing against this. The fine-tuned model consistently produces short, direct paragraph answers, uses **generic drug categories instead of brand names** ("a fever reducer or a pain reliever"), and reliably closes with a doctor-referral safety line.

> **Q: What should I do if I have a mild fever?**
>
> **Before:** *"...I know that acetaminophen or ibuprofen [response cut off at token limit]"*
>
> **After:** *"For a mild fever, try drinking plenty of fluids like water, tea, or clear broths to stay hydrated. You can also use a fever reducer or a pain reliever as directed on the label. Rest is also essential to help your body recover. If your fever persists beyond a few days or worsens over time, see a doctor."*

#### QLoRA (DeepSeek-R1-Distill-7B): reasoning-trace suppression

This base model is a distilled *reasoning* model — its default behavior is to "think out loud" in first person before answering (e.g. "Okay, so I have a mild fever, and I'm not sure what to do... Let me think through this step by step"), often getting cut off by the token limit before reaching any actual advice. Fine-tuning **suppressed this reasoning-trace behavior almost entirely**, producing direct, structured answers matching the training data's style — a more dramatic behavioral change than the LoRA case, since it overrides a strong pretrained tendency rather than just adjusting tone.

> **Q: How do I deal with a sore throat at home?**
>
> **Before:** *"Okay, so I need to figure out how to deal with a sore throat at home. I remember the assistant mentioned that I shouldn't worry unless my symptoms get worse... [continues reasoning, cut off before reaching concrete advice]"*
>
> **After:** *"To help alleviate a sore throat, try drinking warm liquids like tea or broth, and gargling with salt water. You can also use a humidifier to add moisture to the air, and use a throat lozenge or neti pot to soothe the throat. If your sore throat persists or is severe, see a doctor."*

Full before/after transcripts for all six test questions, both models, are saved in `comparison_lora.json` and `comparison_qlora.json` (written to Google Drive by the comparison section of the notebook).

## Live demo: side-by-side chat UI

`index.html` is a single-file front end for asking **both fine-tuned models the same question at once** and comparing their answers, speed, and length.

### How it works

```
 Browser (index.html)  ──HTTPS──▶  ngrok tunnel  ──▶  Flask server in Colab
                                                      ├─ LoRA model  (Qwen2.5-3B, bf16)
                                                      └─ QLoRA model (DeepSeek-R1-7B, 4-bit)
```

The last cell of the notebook loads both models with their adapters, starts a small Flask server, and prints a public ngrok URL. You paste that URL into the page and press **Connect**.

### Features

- **Side-by-side columns**: LoRA (teal) on the left, QLoRA (purple) on the right; columns stack on narrow screens and each answer gets a model tag
- **Same prompt, same settings**: both models receive exactly the same question, system message, and sampling settings
- **Parallel requests**: both models are queried at the same time, and each side fills in as soon as it finishes
- **Per-answer stats**: generation time, number of new tokens, and tokens per second
- **Controls**: max reply length slider (50–400 tokens) and temperature slider (0–1.2)
- **One-click sample questions**: the six test questions from the notebook's comparison section
- **Connection helper**: a status indicator, a saved URL (remembered in `localStorage` when available), and specific error messages for common failures (ngrok interstitial page, tunnel closed, server error)
- **Header info**: after connecting, the column headers show the base model name, quantization, and memory use reported by the server
- Accessible and responsive: keyboard-friendly, visible focus states, `prefers-reduced-motion` respected, light layout that adapts to mobile

### Server API expected by the page

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Returns JSON like `{"models": {"lora": {"base": "...", "quant": "...", "memory_gb": 0.0}, "qlora": {...}}}`. Used by **Connect** to verify the server and fill the column headers. |
| `/chat` | POST | Body: `{"model": "lora" \| "qlora", "message": "...", "max_new_tokens": 200, "temperature": 0.7}`. Returns `{"reply": "...", "seconds": 0.0, "new_tokens": 0, "tokens_per_sec": 0.0}`, or `{"error": "..."}` with a non-200 status. |

The page sends an `ngrok-skip-browser-warning` header with its requests, and the server needs CORS enabled (for example with `flask-cors`) because the page is served from a different origin than the tunnel.

### Running the demo

1. In Colab (T4 GPU runtime), make sure both adapters exist on Drive (`qwen2.5-3b-lora/` and `deepseek-r1-7b-qlora/`).
2. Run the setup cell and the **last cell** of the notebook. It prints an ngrok URL such as `https://xxxx.ngrok-free.app`. (You'll need a free ngrok account and auth token.)
3. Open `index.html` in your browser (double-click it, or host it anywhere static).
4. Paste the ngrok URL and click **Connect**. If you see the ngrok "Visit Site" page instead of JSON, open `<url>/health` in a new tab, click **Visit Site**, then connect again.
5. Click a sample question or type your own and press **Ask both**.

Keep the Colab cell running for as long as you want the demo to stay live; a new session means a new URL. Both models are loaded at once, which fits on a 16GB T4 (roughly 6GB for the bf16 3B model plus roughly 5–6GB for the 4-bit 7B model), but this is the one place where loading them together is intentional, unlike the training runs.

## Challenges encountered (Google Colab)

Several real dependency and environment issues came up while running this on free-tier Colab. Documenting them here since they're common gotchas for anyone reproducing this project:

| Problem | Cause | Fix |
|---|---|---|
| `ImportError: Found an incompatible version of torchao` when calling `get_peft_model()` / `PeftModel.from_pretrained()` | Colab's pre-installed `torchao` version is older than what `peft` expects, even though it isn't actually needed for LoRA/QLoRA | `!pip uninstall -y torchao`, then **restart the runtime** and re-run all cells from the top |
| `ImportError: Using bitsandbytes 4-bit quantization requires bitsandbytes >=0.46.1` when loading the 4-bit QLoRA model | Fresh Colab sessions sometimes have an outdated or missing `bitsandbytes` install | `!pip install -U -q bitsandbytes` (the run used 0.49.2), then **restart the runtime** and re-run all cells from the top |
| `TypeError: SFTConfig.__init__() got an unexpected keyword argument 'max_seq_length'` | `trl` renamed this argument across versions (`max_seq_length` → `max_length`) | Avoided the version-specific kwarg entirely — set `tokenizer.model_max_length` directly instead of passing it to `SFTConfig` |
| `TypeError: SFTTrainer.__init__() got an unexpected keyword argument 'tokenizer'` | `trl` renamed this argument to `processing_class` in newer versions | Used `inspect.signature()` to detect which keyword the installed `trl` version expects, and pass the tokenizer under the correct name automatically |
| Deprecation warnings for `torch_dtype` and `warmup_ratio` | Newer `transformers` (5.x) renamed these (`dtype`, `warmup_steps`) | Harmless for this run; switch to the new names if you pin newer versions |
| Groq API `429 rate_limit_exceeded` errors during dataset generation | Free-tier Groq caps `llama-3.1-8b-instant` at 6,000 tokens/minute; large batch requests exceeded this | Reduced `max_tokens` per call, reduced pairs requested per call, added a fixed delay between calls, and added automatic retry with backoff that reads Groq's suggested wait time from the error message |
| Low initial dataset yield (248 pairs instead of the expected up-to-720 ceiling) | Aggressive-enough deduplication plus some failed/empty generation calls reduced the effective yield | Added incremental saving with resume support, then re-ran the generator a second time to top up the dataset without losing or duplicating the first run's data |
| Browser shows an ngrok HTML page instead of JSON when connecting the demo UI | ngrok's free tier shows a "Visit Site" interstitial on first browser visit | The UI sends `ngrok-skip-browser-warning` and, if it still gets HTML, tells you to open `<url>/health` once and click **Visit Site** |

**General lesson:** because Colab sessions don't persist installed packages between runtimes, and library APIs (`trl` especially) change between versions without warning, it's worth running a standard setup cell at the start of every fresh Colab session:

```python
!pip install -q -U transformers accelerate peft trl datasets bitsandbytes
!pip uninstall -y torchao
```

...followed by a runtime restart, before running any training or inference code.

## Known limitations

This is a **showcase/learning project**, not a production medical tool. Worth being explicit about its limitations:

- **Dataset size (550 examples)** is small by production fine-tuning standards (typically 2,000–5,000+ for reliable results). It's enough to demonstrate a clear, visible behavior shift, but not enough for robust generalization across the full space of home-health questions.
- **Synthetic data quality is not expert-reviewed.** The dataset was LLM-generated and only spot-checked manually, not verified by a medical professional. Some minor factual imprecisions were observed post-training: the QLoRA model paired "fever reducer" with "antihistamine" for a fever, and the LoRA model suggested "a gentle laxative" for constipation — realistic consequences of purely synthetic data generation. The QLoRA model also occasionally mentions a "neti pot" for a child's cough, which is not appropriate general advice for children.
- **Generation-length truncation.** The notebook's comparison uses `MAX_NEW_TOKENS=200`, which cuts off many base-model answers mid-sentence and somewhat exaggerates the apparent verbosity gap between base and fine-tuned outputs — a genuine effect (fine-tuned answers are consistently shorter) but partly a generation-limit artifact worth distinguishing from a pure training effect. The demo UI's length slider lets you test longer limits.
- **Sampled outputs.** Both the comparison and the demo sample with temperature 0.7, so answers vary from run to run; single examples are illustrations, not benchmarks.
- **Demo is temporary and unauthenticated.** The Colab + ngrok setup is meant for personal demos; the URL is public while the cell runs and disappears when the session ends. Don't share it widely.
- **Not intended for real medical use.** Outputs are general, non-diagnostic home-care information by design, and the model is trained to avoid specific dosing — this project is a fine-tuning technique demonstration, not a healthcare product.

## Tech stack

- `transformers`, `peft`, `trl`, `bitsandbytes` (Hugging Face ecosystem)
- Groq API (`llama-3.1-8b-instant`) for dataset generation
- Google Colab (free tier, T4 GPU) for training, evaluation, and hosting the demo server
- Flask + ngrok to expose the Colab models to the browser
- Plain HTML/CSS/JavaScript (no framework, no build step) for the side-by-side UI
- Google Drive for dataset, adapter, and result persistence across Colab sessions

## Setup: Groq API key

`generate_dataset.py` runs **locally** (not in Colab) and calls the Groq API, so you'll need a free API key before running it.

1. Create a free account and generate a key at [console.groq.com/keys](https://console.groq.com/keys).
2. In the project root — the same folder as `generate_dataset.py` — create a file named `.env`.
3. Add your key to it in this exact format — no quotes, no spaces around the `=`:

```dotenv
GROQ_API_KEY=your_actual_key_here
```

4. Install the loader libraries so the script can read it and call the API:

```bash
pip install groq python-dotenv
```

The script loads this automatically via `load_dotenv()` at the top of `generate_dataset.py` — no code changes needed.

**Important:** never commit your `.env` file to GitHub. Add it to `.gitignore` before pushing:

```
.env
```

If a key is ever accidentally exposed (e.g. pasted somewhere public), revoke it immediately from the Groq console and generate a new one — treat any exposed key as compromised. The same applies to your ngrok auth token.

## How to reproduce

**Locally:**
1. Set up your Groq API key as described above.
2. Run `generate_dataset.py` on your local machine to produce `train.jsonl` / `val.jsonl` under `dataset/`.
3. Upload the `dataset/` folder to your Google Drive at this exact path, since the notebook's `DATA_DIR` is hardcoded to look for it there:

```
MyDrive/llm-finetuning/dataset/train.jsonl
MyDrive/llm-finetuning/dataset/val.jsonl
```

If you'd rather use a different path, update the `DATA_DIR` variable near the top of each relevant notebook section to match.

**In Google Colab:**
4. Open `LoRA_QLoRA_Comparative_Fine_Tuning_Home_Health_Assistant.ipynb` in Colab.
5. Set `Runtime → Change runtime type → T4 GPU`.
6. Mount Google Drive and run the **LoRA fine-tuning** section (Qwen2.5-3B).
7. In a fresh runtime, run the **QLoRA fine-tuning** section (DeepSeek-R1-Distill-7B) — keeping this separate from the LoRA run avoids unnecessary VRAM pressure from having two large models loaded at once.
8. Run the **comparison** section, once with `ADAPTER_TYPE = "lora"` and once with `ADAPTER_TYPE = "qlora"`, to generate before/after outputs for each.
9. (Optional) Run the **demo server** cell, copy the printed ngrok URL, and open `index.html` in your browser to compare both models live (see [Live demo]([#live-demo-side-by-side-chat-ui](https://youtu.be/GCIZ5NlJwhY?si=ZiSj1L2A0gNnFUB0))).

Both trained adapters are saved to Google Drive as lightweight LoRA adapter files (a few hundred MB), not merged full models, at:

```
MyDrive/llm-finetuning/qwen2.5-3b-lora/
MyDrive/llm-finetuning/deepseek-r1-7b-qlora/
```

Load them on top of the respective base model at inference time using `peft.PeftModel.from_pretrained()`. Comparison outputs are written to:

```
MyDrive/llm-finetuning/comparison_lora.json
MyDrive/llm-finetuning/comparison_qlora.json
```
