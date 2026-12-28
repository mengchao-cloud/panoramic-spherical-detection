import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'native_ops'))
import pager_native_ops as ext_module
