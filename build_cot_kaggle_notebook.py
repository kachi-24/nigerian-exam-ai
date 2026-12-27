"""Build notebooks/groq_cot_kaggle.ipynb — run CoT generation on Kaggle CPU."""
import json
import os
from pathlib import Path

SCRIPT = Path("src/generate_explanations_cot.py").read_text(encoding="utf-8")
API_KEY = os.environ.get("GROQ_API_KEY", "PASTE_YOUR_GROQ_API_KEY_HERE")

cells = []

def md(src):
    cells.append({"cell_type": "markdown", "metadata": {},
                  "source": src.strip().splitlines(keepends=True)})

def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": src.strip().splitlines(keepends=True)})

md("""# Groq CoT generation — runs on Kaggle CPU (no GPU needed)

**Setup:**
1. Attach `exam-data-scripts` dataset (has `train.jsonl`)
2. Settings → Accelerator: **None/CPU**, Internet: ON
3. **Save Version → Save & Run All** — laptop can be off
4. When done: Versions → Output → download `train_cot.jsonl`""")

code(f'''import os
os.environ["GROQ_API_KEY"] = "{API_KEY}"

# write the generation script
from pathlib import Path
Path("/kaggle/working/generate_explanations_cot.py").write_text(r\'\'\'{SCRIPT}\'\'\', encoding="utf-8")
print("script + key ready")''')

code("""import glob

train_candidates = glob.glob('/kaggle/input/**/train.jsonl', recursive=True)
assert train_candidates, 'train.jsonl not found — attach exam-data-scripts dataset'
train_src = train_candidates[0]
print('train:', train_src)

# find where .env would be — script reads GROQ_API_KEY from env (set in cell 1)
import subprocess, sys
subprocess.run([sys.executable, "/kaggle/working/generate_explanations_cot.py",
                "--data", train_src,
                "--out", "/kaggle/working/train_cot.jsonl",
                "--subjects", "mathematics,physics,chemistry,biology,economics,accounting,commerce",
                "--rpm", "12", "--resume"], check=True)

# verify
n = sum(1 for _ in open('/kaggle/working/train_cot.jsonl', encoding='utf-8'))
enr = sum(1 for l in open('/kaggle/working/train_cot.jsonl', encoding='utf-8') if 'Explanation:' in l)
print(f'RESULT: rows={n} enriched={enr}')
assert n == 6506, f'expected 6506 rows, got {n}'""")

md("""## After the run

1. Notebook → Versions → latest → Output → download `train_cot.jsonl`
2. Upload it + `val.jsonl` as a Kaggle dataset for retraining
3. If the session hits the 12h limit mid-run, the file in Output is partial —
   start a NEW version run with the same cells; `--resume` won't work across
   sessions though (working dir resets), so a partial file means restarting.
   At ~12rpm, 4,580 questions ≈ 6.4h — should fit in one session.""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}

out = Path("notebooks/groq_cot_kaggle.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out, "| cells:", len(cells))
