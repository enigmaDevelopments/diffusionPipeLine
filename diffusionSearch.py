# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = [
#   "nvidia-smi",
#   "torch >= 2.6",
#   "transformers",
#   "diffusers",
#   "accelerate",
# ]
# [[tool.uv.index]]
# name = "pytorch-cuda"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
#
# [tool.uv.sources]
# torch = { index = "pytorch-cuda" }
# ///




import transformers
import diffusers
import json
import os
from pathlib import Path
import subprocess

#global variables
os.chdir(Path(__file__).parent)
appDataPath = Path(os.getenv("LOCALAPPDATA")) / "enigmaDevelopments" / "diffusionPipeLine"
saveFile = appDataPath / "settings.json"
directoryFile = appDataPath/"dir"
profiles = {}
models = {}
currentSettings = {}
loadModelFunctions = { 
    "transformer model": transformers.AutoModel.from_pretrained,
    "diffusion model": diffusers.StableDiffusionPipeline.from_pretrained
}
directory = None
currentProfile = "default"

#helper functions
def clearConsole():
    subprocess.run('cls' if os.name == 'nt' else 'clear', shell=True)
def loadProfiles():
    global saveFile
    global profiles
    with open(saveFile, "r") as file:
        profiles = json.load(file)
def saveProfiles():
    global saveFile
    global profiles
    saveFile.parent.mkdir(parents=True, exist_ok=True)
    with open(saveFile, 'w') as f:
        json.dump(profiles, f)
def loadDirectory():
    global directoryFile
    global directory
    with open(directoryFile, "r") as file:
        directory = Path(file.read())
def saveDirectory():
    global directoryFile
    global directory
    directoryFile.parent.mkdir(parents=True, exist_ok=True)
    with open(directoryFile, 'w') as f:
        f.write(str(directory))
def loadModel(key, modelName):
    global directory
    global models
    global currentSettings
    if key in models:
        oldSetting = currentSettings[key]
        if oldSetting == modelName:
            return False
        old = models[key]
    else:
        oldSetting = None
        old = None
    try:
        models[key] = loadModelFunctions[key](modelName, cache_dir=directory).to("cuda")
        currentSettings[key] = modelName
        return False
    except Exception as e:
        print(f"Error loading model: {e}")
        models[key] = old
        currentSettings[key] = oldSetting
        return True
def loadModels(changes):
    global currentSettings
    isError = False
    for key, value in changes.items():
        isError |= loadModel(key, value)
    return isError
def loadProfileModels(profileName):
    global currentSettings
    global profiles
    global models

    oldModels = models.copy()
    oldSettings = currentSettings.copy()

    for key, value in profiles[profileName].items():
        if (loadModel(key, value)):
            models = oldModels
            currentSettings = oldSettings
            return True
    return False

    
def settingsPage():
    global currentSettings
    clearConsole()
    while True:
        changes = {}
        printedSettings = currentSettings.copy()
        while True:
            print("Settings, enter number to change.")
            print("E: Exit")
            for i, (key, value) in enumerate(printedSettings.items()):
                print(f"{i + 1}. {key}: {value}")
            userInput = input()
            if userInput == "^C":
                break
            if userInput.lower() == "e":
                break
            if userInput.isdigit():
                idx = int(userInput) - 1
                if 0 <= idx < len(printedSettings):
                    selectedKey = list(printedSettings.keys())[idx]
                    newValue = input(f"Enter new value for {selectedKey}: ")
                    changes[selectedKey] = newValue
                    printedSettings[selectedKey] = newValue
            clearConsole()
        clearConsole()
        if not loadModels(changes):
            break
    
def profilesPage():
    global currentSettings
    global profiles
    global currentProfile
    oldProfile = currentProfile
    clearConsole()
    while True:
        while True:
            print("Profiles, enter number to select.")
            print("E: Exit")
            for i, profile in enumerate(profiles.keys()):
                print(f"{'*' if profile == currentProfile else ''}{i + 1}. {profile}")
            print("N: New Profile")
            userInput = input()
            if userInput == "^C":
                break
            if userInput.lower() == "e":
                break
            if userInput.lower() == "n":
                newProfileName = input("Enter name: ")
                profiles[newProfileName] = currentSettings.copy()
                currentProfile = newProfileName
                saveProfiles()
            elif userInput.isdigit():
                idx = int(userInput) - 1
                if 0 <= idx < len(profiles):
                    selectedProfile = list(profiles.keys())[idx]
                    while True:
                        clearConsole()
                        print(f"Selected profile: {selectedProfile}")
                        print("S: Save L: Load")
                        profileInput = input()
                        if userInput == "^C":
                            break
                        if profileInput.lower() == "s":
                            profiles[selectedProfile] = currentSettings.copy()
                            saveProfiles()
                            break
                        elif profileInput.lower() == "l":
                            currentSettings = profiles[selectedProfile]
                            currentProfile = selectedProfile
                            break
            clearConsole()
        clearConsole()
        if currentProfile == oldProfile:
            break           
        if not loadProfileModels(currentProfile):
            break
        currentProfile = oldProfile

def directoryPage():
    global directory
    while True:
        clearConsole()
        print(f"Current model directory: {directory}")
        print("E: Exit")
        if userInput == "^C":
            break
        userInput = input("New Directory: ")
        if userInput.lower() == "e":
            break
        directory = Path(userInput) / "models"
        saveDirectory()
    directory.parent.mkdir(parents=True, exist_ok=True)


#setup
if saveFile.is_file():
    loadProfiles()
if currentProfile not in profiles:
    profiles[currentProfile] = {
        "transformer model": "gpt2",
        "diffusion model": "stable-diffusion-v1-5/stable-diffusion-v1-5"
    }
if directoryFile.is_file():
    loadDirectory()
else:
    directory = appDataPath / "models"
directory.parent.mkdir(parents=True, exist_ok=True)


if loadProfileModels(currentProfile):
    while True:
        userInput = input("S: Settings P: Profiles D: Model Directory\n")
        if userInput == "^C":
            break
        if userInput.lower() == "s":
            settingsPage()
            break
        elif userInput.lower() == "p":
            profilesPage()
            break
        elif userInput.lower() == "d":
            directoryPage()
            break
    




#main loop
while True:
    userInput = input("S: Settings P: Profiles D: Model Directory\nenter a prompt: ")
    if userInput == "^C":
        break
    if userInput.lower() == "s":
        settingsPage()
        continue
    elif userInput.lower() == "p":
        profilesPage()
        continue
    elif userInput.lower() == "d":
        directoryPage()
        continue
    try:
        transformerModel = loadModel(currentSettings["transformer model"])
    except:
        print(f"Error loading model")

