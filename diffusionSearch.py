# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = [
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
# torchvision = { index = "pytorch-cuda" }
# ///



import gc
import torch
import transformers
import diffusers
import json
import os
from pathlib import Path
import subprocess
import random
import concurrent.futures
import threading
import math
from datetime import datetime


#global variables
os.chdir(Path(__file__).parent)
appDataPath = (Path(os.getenv("LOCALAPPDATA")) if os.name == 'nt' else (Path.home() / ".local" / "share")) / "enigmaDevelopments" / "diffusionPipeLine"
saveFile = appDataPath / "settings.json"
directoryFile = appDataPath/"dir"
imageDirectoryFile = appDataPath/"img"
gernerationFile = appDataPath/"generationSettings.json"

profiles = {}
models = {}
currentSettings = {}
generationProfiles = {}
generationSettings = {}
loadModelFunctions = { 
    "Text To Text": ((transformers.AutoModelForImageTextToText.from_pretrained,
                        transformers.AutoProcessor.from_pretrained),
                        (transformers.AutoModelForCausalLM.from_pretrained,
                        transformers.AutoTokenizer.from_pretrained)),
    "Text To Image": ((diffusers.AutoPipelineForText2Image.from_pretrained,),),
    "Image To Text": ((transformers.AutoModelForImageTextToText.from_pretrained,
                        transformers.AutoProcessor.from_pretrained),)
}
directory = None
imageDirectory = None
currentProfile = "default"


#helper functions
def clearConsole():
    subprocess.run('cls' if os.name == 'nt' else 'clear', shell=True)
def loadGenerationSettings():
    global gernerationFile
    global generationProfiles
    with open(gernerationFile, "r") as file:
        generationProfiles = json.load(file)
def saveGenerationSettings():
    global gernerationFile
    global generationProfiles
    gernerationFile.parent.mkdir(parents=True, exist_ok=True)
    with open(gernerationFile, "w") as file:
        json.dump(generationProfiles, file)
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
    with open(saveFile, 'w') as file:
        json.dump(profiles, file)
def loadDirectory():
    global directoryFile
    global directory
    with open(directoryFile, "r") as file:
        directory = Path(file.read())
def saveDirectory():
    global directoryFile
    global directory
    directoryFile.parent.mkdir(parents=True, exist_ok=True)
    with open(directoryFile, 'w') as file:
        file.write(str(directory))
def loadImageDirectory():
    global imageDirectoryFile
    global imageDirectory
    with open(imageDirectoryFile, "r") as file:
        imageDirectory = Path(file.read())
def saveImageDirectory():
    global imageDirectoryFile
    global imageDirectory
    imageDirectoryFile.parent.mkdir(parents=True, exist_ok=True)
    with open(imageDirectoryFile, 'w') as file:
        file.write(str(imageDirectory))
    
def loadModel(key, modelName):
    global directory
    global models
    global currentSettings
    global generationSettings
    if generationSettings["Before Use Location"] == "disk":
        currentSettings[key] = modelName
        models = {}
        return False
    oldSetting = None
    if key in currentSettings:
        oldSetting = currentSettings[key]
        if oldSetting == modelName:
            return False
        
    try:
        function = loadModelFunctions[key][0]
        currentSettings[key] = modelName
        if key == "Text To Text" or key == "Image To Text":
            if oldSetting is not None:
                if oldSetting in models:
                    models[oldSetting][2] -= 1
                    if models[oldSetting][2] <= 0: 
                        del models[oldSetting]
            imageModel = True
            config = transformers.AutoConfig.from_pretrained(modelName, cache_dir=directory)
            if config.model_type not in transformers.models.auto.modeling_auto.MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES:
                imageModel = False
                if key == "Image To Text":
                    raise ValueError(f"Model {modelName} is not an image-to-text model.")
                function = loadModelFunctions[key][1]
            if modelName in models:
                models[modelName][2] += 1
                return False
        elif oldSetting is not None:
            del models[oldSetting]
        dtype = torch.bfloat16
        models[modelName] = function[0](modelName, cache_dir=directory, dtype= dtype).to("cuda" if generationSettings["Before Use Location"] == "vram" else "cpu")
        if key == "Text To Text" or key == "Image To Text":
            tokenizer = function[1](modelName, cache_dir=directory, dtype= dtype)
            models[modelName] = [models[modelName], tokenizer, 1]
            if imageModel:
                tokenizer = tokenizer.tokenizer
            tokenizer.padding_side = "left"
            if tokenizer.pad_token is None and tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
        return False
    except Exception as e:
        print(f"Error loading model: {e}")
        if oldSetting is not None:
            if oldSetting in models:
                if models[oldSetting][2] < 1:
                    del models[oldSetting]
        currentSettings[key] = None
        return True
def loadModels(changes):
    global currentSettings
    isError = False
    for key, value in changes.items():
        isError |= loadModel(key, value)
    gc.collect()
    torch.cuda.empty_cache()
    return isError
def loadProfileModels(profileName):
    global currentSettings
    global generationProfiles
    global generationSettings
    global profiles

    oldSettings = currentSettings.copy()
    oldGenerationSettings = generationSettings.copy()
    generationSettings = generationProfiles[profileName]
    for key, value in profiles[profileName].items():
        if (loadModel(key, value)):
            loadModels(oldSettings)
            generationSettings = generationSettings
            return True
        
    gc.collect()
    torch.cuda.empty_cache()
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
    global generationSettings
    global generationProfiles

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
            if userInput.lower() == "e":
                break
            if userInput.lower() == "n":
                newProfileName = input("Enter name: ")
                profiles[newProfileName] = currentSettings.copy()
                generationProfiles[newProfileName] = generationSettings.copy()
                currentProfile = newProfileName
                saveGenerationSettings()
                saveProfiles()
            elif userInput.isdigit():
                idx = int(userInput) - 1
                if 0 <= idx < len(profiles):
                    selectedProfile = list(profiles.keys())[idx]
                    while True:
                        clearConsole()
                        print(f"Selected profile: {selectedProfile}")
                        print("S: Save L: Load D: Delete E: Exit")
                        profileInput = input()
                        if profileInput.lower() == "s":
                            profiles[selectedProfile] = currentSettings.copy()
                            saveGenerationSettings()
                            saveProfiles()
                            break
                        elif profileInput.lower() == "l":
                            currentProfile = selectedProfile
                            changed = True
                            break
                        elif profileInput.lower() == "d":
                            del profiles[selectedProfile]
                            del generationProfiles[selectedProfile]
                            saveGenerationSettings()
                            saveProfiles()
                            break
                        elif profileInput.lower() == "e":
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
        userInput = input("New Directory: ")
        if userInput.lower() == "e":
            break
        directory = Path(userInput) / "models"
        saveDirectory()
    directory.parent.mkdir(parents=True, exist_ok=True)
def imagedirectoryPage():
    global imageDirectory
    while True:
        clearConsole()
        print(f"Current image directory: {imageDirectory}")
        print("E: Exit")
        userInput = input("New Directory: ")
        if userInput.lower() == "e":
            break
        imageDirectory = Path(userInput) / "images"
    saveImageDirectory()
    imageDirectory.parent.mkdir(parents=True, exist_ok=True)
def generationSettingsPage():
    global generationSettings
    global models
    global currentSettings
    oldLocation = generationSettings["Before Use Location"]
    clearConsole()
    while True:
        print("Current generation settings, enter number to select.")
        print("E: Exit")
        for i, (key, value) in enumerate(generationSettings.items()):
            print(f"{i+1}. {key}: {value}")
        userInput = input()
        if userInput.lower() == "e":
            break
        elif userInput.isdigit():
            idx = int(userInput) - 1
            if 0 <= idx < len(generationSettings):
                key, value = list(generationSettings.items())[idx]
                if key != "Before Use Location":
                    newVaule = input(f"New value for {key}: ")
                    if newVaule.isdigit():
                        generationSettings[key] = int(newVaule)
                else:
                    newVaule = input(f"New value for {key}:\n1.vram\n2.ram\n3.disk\n")
                    if newVaule == "1":
                        generationSettings[key] = "vram"
                    elif newVaule == "2":
                        generationSettings[key] = "ram"
                    elif newVaule == "3":
                        generationSettings[key] = "disk"
        clearConsole()
    if oldLocation == generationSettings["Before Use Location"]:
        return
    models = {}
    if generationSettings["Before Use Location"] == "vram":
        loadModels(currentSettings)


        

def brokenPage():
    while None in currentSettings.values():
        userInput = input("S: Settings G: Generation Settings P: Profiles D: Model Directory I: Image Directory\nenter a prompt: ")
        if userInput.lower() == "s":
            settingsPage()
            continue
        elif userInput.lower() == "p":
            profilesPage()
            continue
        elif userInput.lower() == "g":
            generationSettingsPage()
            continue
        elif userInput.lower() == "d":
            directoryPage()
            continue
        elif userInput.lower() == "i":
            imagedirectoryPage()
            continue

#pipeline functions
def getPrompt(input):
    global models
    global currentSettings
    tokenizer = models[currentSettings["Text To Text"]][1]
    if hasattr(tokenizer, "tokenizer"):
        tokenizer = tokenizer.tokenizer
    EOS = tokenizer.eos_token 
    prompts = (("You will be given a prompt made by a user, you will read the prompt and after " 
                "\"New prompt: \" you will right a more clear propt for a image generator.\n"),
               "A user will give you prompts remake them into something a image generater will be albe to use.\n",
               "The user has made a prompt, try to edit it so a imge genererator can make soming more asstetic.\n",
               "The user will give you a prompt, expand on it for use in an image generator\n")
    shots = (
            ("Orignal prompt: An oil painting of a cat\nNew prompt: Make an image of a cat, "
             "the image should apperare human generated, and use traditional oil painting simulare to"
             "the works of  Vincent van Gogh, Leonardo da Vinci, Claude Monet, ect. Do not make the humaniod"
             f"Do not make the cat scifi or fantacy. Make oil painting of a real life cat.{EOS}\n"),
            ("Orignal prompt: Give me a relistic image of a 3 pool balls\nNew prompt: " 
             "Create an image of pool balls. There should be exactly 3 of them, use a relistic"
             "style as if the image was taken by a camera. Give a relistic backdrop for the balls"
             "such as a pool table. Use good lighting and compotion but dont make it look profetional"
             f"make it looks like it was taken by a average person with a phone.{EOS}\n"),
            ("Orignal prompt: gibe me a anime drawing of a tall gire with red hair and glasses\n"
             "New prompt: Create an image of tall girl girl with red hair and glasses. " 
             "Use a modern anime style without cloning the exact stlye of other artists. "
             f"Use cell shading with dark edges, Keep all line sizes and colors consistant.{EOS}\n"),
            ("Orignal prompt: Make a 16:9 image of a watterfall. Make it in the stle of a 3d model "
             "with a low polygon count. \nNew prompt: Make am image of a waterfall. "
             "The image should have a 16:9 aspect ratio. It should be in the style of an old "
             "3d video game with noticable pollygon gemoitry and low fidelity and streched "
             "textures. Make it look like it is a screen shot from an actal game. "
             f"Make somthing that looks like it is from the nintendo 64 and playstation 1 era.{EOS}\n"),
            ("Original prompt: Make a pixel art knight standing by a campfire\n"
             "New prompt: Create pixel art of a knight sitting beside a small campfire at dusk."
             "Use crisp, deliberate pixel blocks with a limited color palette and clear silhouettes, "
             "avoiding blurry AI smoothing or detailed modern shaders. "
             "keep the perspective flat with no warp on the pixels and "
             "the scene grounded in classic medieval gear and an ordinary forest "
             f"without fantasy magic or other unrelistic featrures. Make it look like a real screen shot.{EOS}\n"),
            ("Original prompt: Draw a retro comic book robot standing in a junkyard\nNew prompt:"
             "Create a comic book illustration of a robot standing in a junkyard. "
             "Use bold ink outlines, halftone dot shading, and a classic 1950s color palette "
             "with consistent line weights across the whole scene. Keep the robot looking like "
             "vintage trask can with limbs like hardware rather than sleek modern "
             "sci-fi or dystopian armor.{EOS}\n")
            )
    gradingCryteria = ("The image will be judged by a human on the visual asstectics "
                       "of the image the likley-hood its ai generated (more likly is bad) "
                       "and the adherence to the prompt.\n") 
    return f"{random.choice(prompts)}{random.choice(["",gradingCryteria])}{"\n".join(random.sample(shots, k = random.randint(0, len(shots))))}\nOriginal prompt: {input}\nNew prompt: "

lock = threading.Lock()
semaphore = threading.BoundedSemaphore(2)
def generateDiffustionPrompt(input, batches):
    global currentSettings
    global models
    global lock
    model = models[currentSettings["Text To Text"]]
    prompts = []
    tokenizer = models[currentSettings["Text To Text"]][1]
    if hasattr(tokenizer, "tokenizer"):
        tokenizer = tokenizer.tokenizer
    with semaphore:
        for _ in range(batches):
            prompts.append(getPrompt(input))
        tokens = tokenizer(text = prompts,        
            return_tensors="pt",
            padding=True,
            truncation=True).to("cuda")
        ran = random.random()
        with lock:
            tokens = tokens.to("cuda")
            if ran < 0.05:
                out = model[0].generate(**tokens, max_new_tokens=64)
            elif ran < 0.2875:
                out = model[0].generate(
                    **tokens,
                    num_beams=random.randint(2,3),
                    repetition_penalty=random.random() + 1,
                    max_new_tokens=64
                )
            elif ran < 0.64375:
                out = model[0].generate(
                    **tokens,
                    do_sample=True,
                    temperature=random.random() ** 3 * 2 + random.random() * .5 + .05,
                    max_new_tokens=64,
                    top_k=int((1-(random.random() ** 2)) * 100)
                )
            else:
                out = model[0].generate(
                    **tokens,
                    do_sample=True,
                    temperature=random.random() ** 3 * 2 + random.random() * .5 + .05,
                    max_new_tokens=64,
                    top_p=(random.random() + 9) * .1 
                )
        inputLen = tokens["input_ids"].shape[1]
        ids = out[:, inputLen:]
        EOS = tokenizer.eos_token

        return [text.split(EOS, 1)[0] for text in model[1].batch_decode(ids, skip_special_tokens=False)]

def gradeImage(images, prompts, numbers):
    global models
    global currentSettings
    global lock
    tokens = models[currentSettings["Image To Text"]][1](
        text=prompts,
        images=images,
        padding=True,
        return_tensors="pt",
    ).to("cuda")
    with lock, torch.no_grad():
        outputs = models[currentSettings["Image To Text"]][0](**tokens)
        lastLogits = outputs.logits[:, -1, :]
    bests = [(float("-inf"), None),(float("-inf"), None),(float("-inf"), None),None]
    for image, row in zip(images, lastLogits):
        score = 0
        for i,num in enumerate(numbers):
            score += i * row[num]
        bests[3] = (score, image)
        for i in range(2,-1,-1):
            if bests[i][0] < bests[i+1][0]:
                bests[i], bests[i+1] = bests[i+1], bests[i]
            else:
                break
    del bests[3]
    return bests


    

def pipeLine(input):
    global currentSettings
    global models
    global generationSettings
    global imageDirectory
    global directory
    totalImages = generationSettings["Total Images"]
    textBatch = generationSettings["Text Batch"]
    imageBatch = generationSettings["Image Batch"]
    gradeBatch = generationSettings["Grade Batch"]
    dtype = torch.bfloat16
    if generationSettings["Before Use Location"] == "disk":
        models = {}
        config = transformers.AutoConfig.from_pretrained(currentSettings["Text To Text"], cache_dir=directory)
        imageModel = config.model_type in transformers.models.auto.modeling_auto.MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
        index = 0 if imageModel else 1
        models[currentSettings["Text To Text"]] = (loadModelFunctions["Text To Text"][index][0](currentSettings["Text To Text"], cache_dir=directory, dtype= dtype).to("cuda"),
        loadModelFunctions["Text To Text"][index][1](currentSettings["Text To Text"], cache_dir=directory, dtype= dtype))
        tokenizer = models[currentSettings["Text To Text"]][1]
        if imageModel:
            tokenizer = tokenizer.tokenizer
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
    elif generationSettings["Before Use Location"] == "ram":
        models[currentSettings["Text To Text"]] = models["Text To Text"].to("cuda")
    prompts = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(generateDiffustionPrompt, input, min((i+1)*textBatch,totalImages) - (i*textBatch)) 
                   for i in range(math.ceil(totalImages / textBatch))]
        for future in concurrent.futures.as_completed(futures):
            prompts.extend(future.result())
    dtype = torch.bfloat16
    if generationSettings["Before Use Location"] == "disk":
        models = {}
        models[currentSettings["Text To Image"]] = loadModelFunctions["Text To Image"][0][0](currentSettings["Text To Image"], cache_dir=directory, dtype= dtype).to("cuda")
    elif generationSettings["Before Use Location"] == "ram":
        models[currentSettings["Text To Text"]] = models["Text To Image"].to("cpu")
        models[currentSettings["Text To Image"]] = models["Text To Image"].to("cuda")
    random.shuffle(prompts)
    images = []
    for _ in range(math.ceil(totalImages / imageBatch)):
        usedprompts = prompts[:imageBatch]
        prompts = prompts[imageBatch:]
        out = models[currentSettings["Text To Image"]](
               prompt = usedprompts,
               num_inference_steps=random.randint(10,50),
               guidance_scale=random.random() * 10 + 5
        ).images
        images.extend(out)
        usedprompts = None
    if generationSettings["Before Use Location"] == "disk":
        models = {}
        models[currentSettings["Image To Text"]] = (loadModelFunctions["Image To Text"][0][0](currentSettings["Image To Text"], cache_dir=directory, dtype= dtype).to("cuda"),
        loadModelFunctions["Image To Text"][0][1](currentSettings["Image To Text"], cache_dir=directory, dtype= dtype))
        tokenizer = models[currentSettings["Image To Text"]][1].tokenizer
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
    elif generationSettings["Before Use Location"] == "ram":
        models[currentSettings["Text To Image"]] = models["Text To Image"].to("cpu")
        models[currentSettings["Image To Text"]] = models["Image To Text"].to("cuda")
    bests = [(float("-inf"), None),(float("-inf"), None),(float("-inf"), None), None]
    prompt = ("Look at the provided image, and grade or a scale of 1-5 "
        "using only 1 number as output. garde on 3 cryteria. A) "
        f"Aherence to the propmt: {input}. B) The quality and "
        "asstetics of the image and C) The liklyhood the image is"
        "made by AI with more points the more likly it is to be human "
        "made, there will be a mix of human and AI made images in the "
        "grading pool.")
    nums = models[currentSettings["Image To Text"]][1].tokenizer.encode(("1","2","3","4","5"))
    toTokenize = ()
    futures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        for _ in range(math.ceil(totalImages / gradeBatch)):
            usedImages = images[:gradeBatch]
            images = images[gradeBatch:]
            if len(toTokenize) != len(usedImages):
                toTokenize = [
                    (
                        {
                            "role": "user",
                            "content": [
                                {"type": "image"},
                                {"type": "text", "text": prompt},
                            ],
                        },
                    )
                    for _ in usedImages]
                prompts = [
                    models[currentSettings["Image To Text"]][1].apply_chat_template(msg, add_generation_prompt=True)
                    for msg in toTokenize
                ]
            futures.append(executor.submit(gradeImage, usedImages, prompts, nums))
        for future in concurrent.futures.as_completed(futures):
            newBests = future.result()
            for i in range(2,-1,-1):
                bests[3] = newBests[i]
                for j in range(2,-1,-1):
                    if bests[j][0] < bests[j+1][0]:
                        bests[j], bests[j+1] = bests[j+1], bests[j]
                    else:
                        break
    del bests [-1]
    for i, (_, img) in enumerate(bests):
        if img is not None:
            img.save(imageDirectory / f"{datetime.now().strftime("%Y%m%d_%H%M%S")}-{i+1}.png")




#setup
if gernerationFile.is_file():
    loadGenerationSettings()
if saveFile.is_file():
    loadProfiles()
if currentProfile not in profiles:
    profiles[currentProfile] = {
        "Text To Text": "Qwen/Qwen2.5-VL-3B-Instruct",
        "Text To Image": "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "Image To Text": "Qwen/Qwen2.5-VL-3B-Instruct"
    }
    generationProfiles[currentProfile] = {
        "Total Images": 200,
        "Text Batch": 25,
        "Image Batch": 10,
        "Grade Batch": 10,
        "Before Use Location" : "vram"
    }
if "big" not in profiles:
    profiles["big"] = {
        "Text To Text": "Qwen/Qwen2.5-14B-Instruct",
        "Text To Image": "stabilityai/stable-diffusion-xl-base-1.0",
        "Image To Text": "Qwen/Qwen2.5-VL-7B-Instruct"
    }
    generationProfiles["big"] = {
        "Total Images": 300,
        "Text Batch": 10,
        "Image Batch": 5,
        "Grade Batch": 3,
        "Before Use Location" : "disk"
    }


if directoryFile.is_file():
    loadDirectory()
else:
    directory = appDataPath / "models"
if imageDirectoryFile.is_file():
    loadImageDirectory()
else:
    imageDirectory = appDataPath / "images"
directory.mkdir(parents=True, exist_ok=True)
imageDirectory.mkdir(parents=True, exist_ok=True)
generationSettings = generationProfiles[currentProfile]

if loadProfileModels(currentProfile):
    currentSettings = {
        "Text To Text": None,
        "Text To Image": None,
        "Image To Text": None,
    }

    




#main loop
while True:
    brokenPage()
    userInput = input("S: Settings G: Generation Settings P: Profiles D: Model Directory I: Image Directory\nenter a prompt: ")
    if userInput.lower() == "s":
        settingsPage()
        continue
    elif userInput.lower() == "p":
        profilesPage()
        continue
    elif userInput.lower() == "g":
        generationSettingsPage()
        continue
    elif userInput.lower() == "d":
        directoryPage()
        continue
    elif userInput.lower() == "i":
        imagedirectoryPage()
        continue
    pipeLine(userInput)

