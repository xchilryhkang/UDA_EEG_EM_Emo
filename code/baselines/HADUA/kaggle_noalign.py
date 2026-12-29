"""Kaggle: HADUA without alignment (MMD and CMMD off), SEED-IV, arms U and S, seeds 0 1 2 (405 runs).

Paste into one cell, or run as a script. Needs: GPU on, Internet on, the private dataset with seed4_features.npz and seed4_meta.csv attached.
Output, only this folder: /kaggle/working/hadua_noalign/ = summary.txt, per_person.csv, per_run.csv, runs.jsonl,
preds.zip, models.zip. The code is cloned outside /kaggle/working, so it does not end up in the output.
"""
import shutil
import subprocess
import sys

CODE = "/kaggle/temp/repo"
shutil.rmtree(CODE, ignore_errors=True)
subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/xchilryhkang/UDA_EEG_EM_Emo.git", CODE], check=True)
cmd = [sys.executable, "-u", f"{CODE}/code/baselines/HADUA/run_seed4.py", "--out", "/kaggle/working/hadua_noalign",
       "--seeds", "0", "1", "2", "--save-model", "--pack", "--no-align"]
with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as p:
    for line in p.stdout:
        print(line, end="", flush=True)
if p.returncode:
    raise RuntimeError(f"run_seed4.py stopped with code {p.returncode}")
