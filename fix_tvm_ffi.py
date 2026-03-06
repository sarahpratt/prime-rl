# Monkey-patch tvm_ffi to skip permission errors during library search
import sys
from pathlib import Path

# Patch before tvm_ffi is imported
def patched_exists(self):
    try:
        self.stat()
        return True
    except (OSError, PermissionError):
        return False

Path.exists = patched_exists
