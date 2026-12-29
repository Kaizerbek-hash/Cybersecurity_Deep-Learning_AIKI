# A2

Open this folder as a project in PyCharm. The project interpreter is
`.venv\Scripts\python.exe` (Python 3.12).

Open `part1_phishing.ipynb` and use the IDE-managed Jupyter server with the project
interpreter. Run cells in order from the top. This environment uses PyTorch's CPU
build, as pinned in `requirements.txt`; model training will run on the CPU.

The datasets are already extracted under `data/`. Keep the notebook working
directory set to this project folder so its relative paths resolve correctly.

To recreate the environment from PowerShell in this folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Recreating requires an installed Python 3.12. The current environment was created
with the locally available Python 3.12.16 interpreter.

`part2_logs.ipynb`, `part3_handover.ipynb`, and `predict.py` are empty starter files
in the original archive.


Created by Varymas and Kaizer.