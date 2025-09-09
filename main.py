import os
from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline
import torch
from PIL import Image

# ----------------------------
# Install Dependencies
# ----------------------------
!pip install diffusers transformers accelerate

# ----------------------------
# 1️⃣ Set cache folder inside project
# ----------------------------
project_cache = os.path.join(os.getcwd(), "hf_cache")
os.makedirs(project_cache, exist_ok=True)

os.environ["HF_HOME"] = project_cache
os.environ["TRANSFORMERS_CACHE"] = project_cache
os.environ["DIFFUSERS_CACHE"] = project_cache
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

print(f"Models will be cached in: {project_cache}")

# ----------------------------
# 2️⃣ Load model (same weights for txt2img & img2img)
# ----------------------------
model_id = "prompthero/openjourney"  # ~1GB
device = "cuda" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if device == "cuda" else torch.float32

print(f"Using device: {device}")
txt2img_pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch_dtype).to(device)
img2img_pipe = StableDiffusionImg2ImgPipeline.from_pretrained(model_id, torch_dtype=torch_dtype).to(device)

# ----------------------------
# 3️⃣ Text-to-Image
# ----------------------------
prompt = "a lady is walking on the street, cinematic, high detail"
print(f"Generating text2img for prompt: {prompt}")

image = txt2img_pipe(prompt, guidance_scale=7.5).images[0]
image.save("text2img_result.png")
print("✅ Saved text2img_result.png")

# ----------------------------
# 4️⃣ Image + Prompt (Img2Img)
# ----------------------------
init_image = Image.open("text2img_result.png").convert("RGB")  # use your own input image
init_image = init_image.resize((512, 512))  # must resize to model input

new_prompt = "make her walking in a rainy street, cyberpunk neon lights"
print(f"Generating img2img for prompt: {new_prompt}")

img2img_result = img2img_pipe(
    prompt=new_prompt,
    image=init_image,
    strength=0.7,          # how much to transform (0.3 = slight change, 0.9 = big change)
    guidance_scale=7.5
).images[0]

img2img_result.save("img2img_result.png")
print("✅ Saved img2img_result.png")