import transformers
import json
import os
from pathlib import Path

os.chdir(Path(__file__).parent)
saveFile = Path("data/settings.json")

if saveFile.is_file():
    with open(saveFile, "r") as file:
        settings = json.load(file)
else:
    settings = {
        "default": {
            "model": "gpt2"
        }
    }
    saveFile.parent.mkdir(parents=True, exist_ok=True)
    with open(saveFile, 'w') as f:
        json.dump(settings, f)

currentSettings = settings["default"]

transformerModel = transformers.AutoModel.from_pretrained(currentSettings["model"], cache_dir="data")

