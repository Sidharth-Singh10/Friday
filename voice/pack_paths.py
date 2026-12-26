"""Study pack locations shared by the audio engine and library browser."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("FRIDAY_HOME", Path.home()/".cache/friday-eou"))
PACK = Path(__file__).with_name("attention.json")
