"""Execute with this Python environment and save all tables, figures and conclusions."""
import os
import sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

ROOT = Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR'] = '/tmp/recsys-matplotlib'
os.environ['HF_HOME'] = str(ROOT / 'cache' / 'huggingface')
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['OPENBLAS_NUM_THREADS'] = '4'
path = ROOT / 'experiments.ipynb'
nb = nbformat.read(path, as_version=4)
manager = KernelManager(kernel_name='python3')
manager.kernel_spec.argv = [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}']
client = NotebookClient(nb, km=manager, timeout=3600, resources={'metadata': {'path': str(ROOT)}})
try:
    client.execute()
finally:
    nbformat.write(nb, path)
print('Executed and saved:', path)
