import transformers
import json
import os
from pathlib import Path
import subprocess

def clearConsole():
    subprocess.run('cls' if os.name == 'nt' else 'clear', shell=True)
def loadProfiles(saveFile):
    with open(saveFile, "r") as file:
        return json.load(file)
def saveProfiles(saveFile, profiles):
    saveFile.parent.mkdir(parents=True, exist_ok=True)
    with open(saveFile, 'w') as f:
        json.dump(profiles, f)
def settingsPage():
    while True:
        clearConsole()
        print("Settings, enter number to change.")
        print("E: Exit")
        for i, (key, value) in enumerate(currentSettings.items()):
            print(f"{i + 1}. {key}: {value}")
        userInput = input()
        if userInput.lower() == "e":
            break
        if userInput.isdigit():
            idx = int(userInput) - 1
            if 0 <= idx < len(currentSettings):
                selectedKey = list(currentSettings.keys())[idx]
                newValue = input(f"Enter new value for {selectedKey}: ")
                currentSettings[selectedKey] = newValue

os.chdir(Path(__file__).parent)
saveFile = Path("data/settings.json")

if saveFile.is_file():
    with open(saveFile, "r") as file:
        profiles = json.load(file)
else:
    profiles = {
        "default": {
            "transformer model": "gpt2"
        }
    }
    saveProfiles(saveFile, profiles)

currentSettings = profiles["default"]
while True:
    userInput = input("S: Settings P: Profiles\nenter a prompt:")
    if userInput.lower() == "s":
        settingsPage()
        continue
    elif userInput.lower() == "p":
        ...
    transformerModel = transformers.AutoModel.from_pretrained(currentSettings["transformer model"], cache_dir="data")

