# Ask or Answer? An agriculture orchestrator with VQA

Week-1 starter kit. Goal of this week: get the pipeline running on 50 MIRAGE dev
cases and make the **go / no-go call on Dec 17**.

```
src/
  contracts.py          typed messages every agent returns (Pydantic)
  llm.py                Ollama client: JSON replies, one retry, latency; mock clients for tests
  cache.py              cache-then-ablate: signals/<split>/<agent>/<case_id>.json, resumable
  data/mirage.py        MIRAGE MMMT loader (dialogue, label, images from the HF zip)
  agents/vision.py      Agent 1: top-5 problems with probabilities from 3 samples
  baselines/b1_self_judge.py   Baseline B1: one model decides ask/answer by itself
  signals.py            turns cached reports into numbers (top1, margin, entropy, plant_conf)
scripts/
  00_download_images.py optional, 1.3 GB, only before full runs
  01_explore_data.py    look at the data
  02_run_pilot.py       run vision agent + B1 on the pilot cases (resumable)
  03_analyse_pilot.py   AUROC per signal, B1 accuracy, GO / NOT YET
tests/test_offline.py   runs without GPU, model or dataset
notebooks/kaggle_pilot.ipynb  the pilot on Kaggle's free GPUs, start to finish
config.yaml             every setting in one place
```

## 1. Set up (Windows laptop, RTX 5060)

1. **Python 3.11 or 3.12** from python.org (tick "Add to PATH").
2. **Ollama 0.12.7 or newer** from ollama.com. Older versions cannot run Qwen3-VL.
   Ollama brings its own CUDA, so you do not need to install PyTorch or CUDA for this week.
   Update the NVIDIA driver first if it is old: RTX 50-series cards need a recent one.
3. In a terminal, in this folder:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest -q
```

`pytest` should print `7 passed`.

**Where the models run.** The reported results use the 8B model set in `config.yaml`
(about 9 GB for the vision model), run on Kaggle's free GPUs (2×T4) or the college A5000.
The laptop is for coding, `--mock` runs and the app. To try a real model on the laptop
for a quick check only, pull `qwen3-vl:4b-instruct` and pass it temporarily in
`config.yaml`; never report those numbers. On Linux or the college machine, use `source .venv/bin/activate`.

Optional but recommended: create a free Hugging Face account, make a read token, and run
`huggingface-cli login`. Anonymous downloads get throttled.

## 2. Run the week-1 steps

```bat
python scripts\01_explore_data.py --limit 50            :: look at cases, check images load
python scripts\02_run_pilot.py --mock --limit 20        :: dry run with fake replies (seconds)
python scripts\03_analyse_pilot.py --mock               :: checks the analysis runs
```

Then on the GPU machine. **On Kaggle:** upload `notebooks/kaggle_pilot.ipynb` (File → Import Notebook),
set Accelerator to GPU T4 x2 and Internet On, and run all cells; it does everything below and gives you
`pilot_outputs.zip` to download. **On the A5000**, with Ollama running and the model pulled:

```bash
python scripts/02_run_pilot.py --limit 10     # real model, smoke test
python scripts/02_run_pilot.py                # real pilot: 50 dev cases
python scripts/03_analyse_pilot.py            # the go / no-go report
```

Expect roughly 4 model calls per case (3 vision samples + B1), so roughly **15 to 60 minutes
for 50 cases** with the 8B model (a guess; the pilot measures it). Stop any time with Ctrl+C: a rerun skips finished cases.
Results land in `results/pilot_dev.json`.

## 3. Reading the go / no-go report

* **AUROC** says how well a signal alone separates "expert asked" from "expert answered".
  0.5 is a coin flip, 1.0 is perfect. We need at least one signal at **0.65 or more** whose
  95% range does not include 0.5 (otherwise it may be luck: with 50 cases the range is wide).
  Only the direction we predicted in advance counts (e.g. low confidence -> expert asks).
  A signal that is clearly the other way round is flagged for you to inspect: interesting,
  but counting it after seeing the data would be cherry-picking.
* **B1** is the number the orchestrator must beat. The MIRAGE paper reports single
  models getting this decision right about 63% of the time; with a 4B model, expect lower.
* **GO** means: build agents 2 to 6 (second opinion, information gap, retrieval,
  question, responder) on top of this cache. **NOT YET** means: read the failed cases in
  `signals/dev/vision/`, fix the prompt, and try 100 cases. If there is still no signal
  by Dec 20, we switch to the analysis-paper plan.

## 4. Rules that keep the results valid

* **Never look at the test split** until the final run. Tune only on dev, build retrieval only from train.
* **Same model everywhere.** The model name, quantisation and prompt version are saved in
  every cached file. If you move to the A5000, rerun 30 cases on both machines and check
  the answers match before mixing results.
* **Change a prompt → bump its `PROMPT_VERSION`** and rerun into a fresh `signals/` folder.
* The cache is the experiment. Back up `signals/` (Google Drive is fine).

## 5. Common problems

| What you see | Fix |
|---|---|
| `ConnectionError` to `localhost:11434` | Start Ollama (open the app, or run `ollama serve`). |
| `model not found` | `ollama pull <the name in config.yaml>`. |
| Very slow, GPU not used | Run `ollama ps`: it should say 100% GPU. Close other GPU apps; lower `max_image_side` to 512. |
| Out of memory | Lower `num_ctx` to 4096 in `config.yaml`. |
| Many `invalid JSON` errors | Look at a failed file in `signals/dev/vision/`; tighten the prompt and bump `PROMPT_VERSION`. |
| HF download throttled | `huggingface-cli login` with a free token. |

## Data note

MIRAGE (Project-AgML/MIRAGE) is CC-BY-SA 4.0. The label is the expert's real decision
(`<Clarify>` or `<Respond>`) in `raw_metadata`. Images are stored in one zip per config,
named by their sha256; `src/data/mirage.py` handles this. Some "next expert message"
texts read as if they were rewritten by a model: we score the decision label, so this
does not affect week 1, but check it before using those texts for answer-quality scoring.
