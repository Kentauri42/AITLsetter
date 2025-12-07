import subprocess
import sys
import os

req = "requirements.txt"

if not os.path.exists(req):
    raise FileNotFoundError("requirements.txt missing")

subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", req])

print("All dependencies installed.")
k = input("l")
k += 1