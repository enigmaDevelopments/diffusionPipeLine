# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = [
#   "nvidia-smi",
#   "torch >= 2.6",
#   "transformers",
#   "diffusers",
#   "torchvision",
#   "sentence-transformers",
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
import sentence_transformers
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
    "Text To Text": (transformers.AutoModelForImageTextToText.from_pretrained,
                        transformers.AutoModelForCausalLM.from_pretrained),
    "Text To Image": diffusers.StableDiffusionPipeline.from_pretrained,
    "Image To Text": transformers.AutoModelForImageTextToText.from_pretrained,
    "Text Comparison" : lambda model, cache_dir:
                    (sentence_transformers.SentenceTransformer(model,cache_folder = cache_dir))
}
directory = None
currentProfile = "default"
toDelete = []

#helper functions
def clearConsole():
    subprocess.run('cls' if os.name == 'nt' else 'clear', shell=True)
def loadProfiles():
    global saveFile
    global profiles
    global imageModels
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
    global toDelete
    old = None
    oldSetting = None
    if key in currentSettings:
        oldSetting = currentSettings[key]
        if oldSetting == modelName:
            return False
        if currentSettings[key] in models:
            old = models[key]
        
    oldToDelete = toDelete.copy()
    try:

        function = loadModelFunctions[key]
        if key == "Text To Text" or key == "Image To Text":
            config = transformers.AutoConfig.from_pretrained(modelName, cache_dir=directory)
            if config.model_type not in transformers.models.auto.modeling_auto.MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES:
                if key == "Image To Text":
                    raise ValueError(f"Model {modelName} is not an image-to-text model.")
                function = loadModelFunctions[key][1]
            elif key == "Text To Text":
                function = loadModelFunctions[key][0]
            if old is not None:
                models[oldSetting][0] -= 1
                if models[oldSetting][0] <= 0:
                    toDelete.append(oldSetting)
            if modelName in models:
                models[modelName][0] += 1
                return False

        models[modelName] = [1, function(modelName, cache_dir=directory).to("cuda")]
        currentSettings[key] = modelName
        return False
    except Exception as e:
        print(f"Error loading model: {e}")
        toDelete = oldToDelete
        models[key] = old
        currentSettings[key] = oldSetting
        return True
def loadModels(changes):
    global currentSettings
    isError = False
    for key, value in changes.items():
        isError |= loadModel(key, value)
    toDelete.clear()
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
    toDelete.clear()
    return False

    
def settingsPage():
    global currentSettings
    global currentProfile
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
        if len(changes) == 0:
            break
        currentProfile = None
        if not loadModels(changes):
            break
    
def profilesPage():
    global currentSettings
    global profiles
    global currentProfile
    oldProfile = currentProfile
    changed = False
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
                            currentProfile = selectedProfile
                            changed = True
                            break
            clearConsole()
        clearConsole()
        if currentProfile == oldProfile or not changed:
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
        "Text To Text": "gpt2",
        "Text To Image": "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "Image To Text": "Qwen/Qwen2.5-VL-3B-Instruct",
        "Text Comparison" : "sentence-transformers/all-MiniLM-L6-v2"
    }
if directoryFile.is_file():
    loadDirectory()
else:
    directory = appDataPath / "models"
directory.parent.mkdir(parents=True, exist_ok=True)


if loadProfileModels(currentProfile):
    currentSettings = {
        "Text To Text": None,
        "Text To Image": None,
        "Image To Text": None,
        "Text Comparison" : None
    }
    while None in currentSettings.values():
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

