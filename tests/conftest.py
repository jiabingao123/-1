import sys
import os

# Add the scripts_2 directory to the Python path so that test modules
# can import project modules directly.
SCRIPTS_2_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "scripts_2")
sys.path.insert(0, os.path.abspath(SCRIPTS_2_DIR))
