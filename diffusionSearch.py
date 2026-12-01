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
    global currentSettings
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
def profilesPage():
    global currentSettings
    global profiles
    while True:
        clearConsole()
        print("Profiles, enter number to select.")
        print("E: Exit")
        for i, profile in enumerate(profiles.keys()):
            print(f"{i + 1}. {profile}")
        print("N: New Profile")
        userInput = input()
        if userInput.lower() == "e":
            break
        if userInput.lower() == "n":
            newProfileName = input("Enter name: ")
            profiles[newProfileName] = currentSettings.copy()
            saveProfiles(saveFile, profiles)
        elif userInput.isdigit():
            idx = int(userInput) - 1
            if 0 <= idx < len(profiles):
                selectedProfile = list(profiles.keys())[idx]
                while True:
                    clearConsole()
                    print(f"Selected profile: {selectedProfile}")
                    print("S: Save L: Load")
                    profileInput = input()
                    if profileInput.lower() == "s":
                        profiles[selectedProfile] = currentSettings.copy()
                        saveProfiles(saveFile, profiles)
                        break
                    elif profileInput.lower() == "l":
                        currentSettings = profiles[selectedProfile]
                        break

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

currentSettings = profiles["default"].copy()
while True:
    userInput = input("S: Settings P: Profiles\nenter a prompt:")
    if userInput.lower() == "s":
        settingsPage()
        continue
    elif userInput.lower() == "p":
        profilesPage()
        continue
    try:
        transformerModel = transformers.AutoModel.from_pretrained(currentSettings["transformer model"], cache_dir="data")
    except:
        print(f"Error loading model")

