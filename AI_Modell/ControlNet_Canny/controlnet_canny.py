import torch
import safetensors
import safetensors.torch
import numpy as np
import io
import base64
from PIL import Image
# from transformers import DPTFeatureExtractor, DPTForDepthEstimation
from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline, AutoencoderKL, StableDiffusionControlNetPipeline, StableDiffusion3ControlNetPipeline, SD3ControlNetModel
from flask import Flask, request, jsonify
import time
from torch.profiler import profile, record_function, ProfilerActivity
from io import BytesIO
import requests
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from DB.db import sqlite_handler

controlnet_cond_scale = 0.7
guidance_scale = 4.0
num_inference_steps = 10

print(f"Guidance Scale: {guidance_scale}") 
print(f"ControlNet Scale: {controlnet_cond_scale}")
print(f"Num Inference Steps: {num_inference_steps}")
#Ausgabeinfo mit welchen Torch-Datentypen die Modelle geladen wurden
print(f"PyTorch Version: {torch.__version__}")

#track the activities supported by the profiler
torch.profiler.profiler.supported_activities()

app = Flask(__name__)
app.logger.addHandler(sqlite_handler)
app.logger.setLevel("INFO")

app.logger.info(f"Hyperparameter: Guidance Scale: {guidance_scale}, ControlNet Scale: {controlnet_cond_scale}, Num Inference Steps: {num_inference_steps}")
app.logger.info("...Starte Messreihe...")


# Stable Diffusion XL ControlNet Pipeline

#track cpu and gpu activities
with profile(activities=[ProfilerActivity.CPU, 
    ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True) as prof:
    torch.cuda.synchronize("cuda")
    start_ns = time.perf_counter_ns()

    controlnet = ControlNetModel.from_pretrained(
        "diffusers/controlnet-canny-sdxl-1.0",
        local_files_only=True,
        torch_dtype=torch.float16
    ).to("cuda")

    print(f"ControlNet dtype: {controlnet.dtype}")
    torch.cuda.synchronize("cuda")
    inference_time = (time.perf_counter_ns() - start_ns) / 1_000_000
    end_ns = time.perf_counter_ns()
    print(f"Load ControlNet Time: {inference_time} ms")

print("HW Stats: ControlNet ")
print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))

with profile(activities=[ProfilerActivity.CPU, 
    ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True) as prof:
    torch.cuda.synchronize("cuda")
    start_ns = time.perf_counter_ns()

    vae = AutoencoderKL.from_pretrained(
    "madebyollin/sdxl-vae-fp16-fix",
    local_files_only=True, 
    torch_dtype=torch.float16
    ).to("cuda")
    print(f"VAE dtype: {vae.dtype}")
    torch.cuda.synchronize("cuda")
    inference_time = (time.perf_counter_ns() - start_ns) / 1_000_000
    end_ns = time.perf_counter_ns()
    print(f"Load VAE Time: {inference_time} ms")
print("HW Stats: VAE ")
print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))
    
with profile(activities=[ProfilerActivity.CPU, 
    ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True) as prof:
    torch.cuda.synchronize("cuda")
    start_ns = time.perf_counter_ns() 

    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        controlnet=controlnet,
        local_files_only=True,
        vae=vae,
        variant="fp16",
    	use_safetensors=True,
    	torch_dtype=torch.float16
    	).to("cuda")
    #print(f"Torch type: {torch_dtype}")
    print(f"SDXL ControlNet Pipeline dtype: {pipe.dtype}")
    torch.cuda.synchronize("cuda")
    inference_time = (time.perf_counter_ns() - start_ns) / 1_000_000
    end_ns = time.perf_counter_ns()
    print(f"Load SDXL ControlNet Pipeline Time: {inference_time} ms")
print("HW Stats: SDXL ControlNet Pipeline ")
print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))

@app.route('/ping', methods=['GET'])
def ping():
    return jsonify({'message': 'Server is alive'}), 200

@app.route('/predict', methods=['POST'])
def predict():
    print("Received /predict request")
    #logs an die SQLite-Datenbank senden
    app.logger.info("Received /predict request")
    print("Daten werden an DB übermittelt")
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    image_file = request.files['image']
    depth_map = Image.open(image_file.stream).convert('L')
    depth_map = np.array(depth_map)  # Convert to numpy array for processing
    depth_map = depth_map[:, :, None]
    depth_map = np.concatenate([depth_map, depth_map, depth_map], axis=2)
    print(depth_map.shape)
    input_tensor = Image.fromarray(depth_map)

    prompt = request.form.get('prompt')
    print("Prompt: ", prompt)
    negative_prompt = """deformed, distorted, disfigured, bad anatomy, extra limbs, missing arms, missing legs, extra arms, extra legs, mutated hands and fingers,
                    missing limbs, fused limbs, twisted body, mutated hands, extra fingers, bad proportions, gross proportions, mutated, 
                    melted, morphing, glitch, artifact, artifacts, blurry, out of focus, low resolution, jpeg artifacts, watermark, text, 
                    gibberish, merged people, overlapping bodies, extra feet, twisted ankles, extra heads, faceless, mannequin, doll, uncanny, 
                    stiff pose, awkward limb, broken geometry, warped glass, melting metal, floating parts, detached straps, tangled wires, 
                    smudged, smeared, over-smoothed, plastic texture, anime, cartoon, 3d render, low-poly, pixelated, oversaturated, underexposed, overexposed, harsh shadows, unnatural lighting"""
    
    with profile(activities=[ProfilerActivity.CPU, 
    ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True) as prof:
    
        # Inferenzzeit Messung
        torch.cuda.synchronize("cuda")
        start_ns = time.perf_counter_ns()
        gen_image = pipe(
            prompt=prompt, image=input_tensor, guess_mode=True, 
            controlnet_conditioning_scale=controlnet_cond_scale, # Wertebereich theoretisch: 0.0 - 2.0
            #:0.3	Hohe gestalterische Freiheit, 0.5	Ausgewogene Kontrolle, 0.7	Deutliche Orientierung an der Tiefenstruktur, 1.0	Volle ControlNet-Ausgangsstärke
            #1.2	Verstärkte strukturelle Konditionierung
            negative_prompt=negative_prompt,
            guidance_scale=guidance_scale, 
            num_inference_steps=num_inference_steps).images[0]
        torch.cuda.synchronize("cuda")
        inference_time = (time.perf_counter_ns() - start_ns) / 1_000_000
        end_ns = time.perf_counter_ns()
        print(f"Inference Time: {inference_time} ms")
        app.logger.info(f"Inference Time: {inference_time} ms")
    #print(f"Pipe Parameter: {pipe.__dict__}")
    app.logger.info(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))
    
    buffered = io.BytesIO()
    gen_image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")

    send_to_realesrgan(
        gen_image,
        image_file.filename,
        request.headers.get("X-Run-ID")
    )

    return jsonify({'result': img_str})


def send_to_realesrgan(gen_image, input_filename, run_id):
    print("Sending generated image to Real-ESRGAN for upscaling...")
    image_buffer = BytesIO()

    gen_image.save(
        image_buffer,
        format="PNG"
    )

    image_buffer.seek(0)
    file_name = Path(input_filename).stem if input_filename else "image"
    file_name = file_name or "image"
    print(f"File name: {file_name}")
    headers = {"X-Run-ID": run_id} if run_id else {}
    response = requests.post(
        "http://127.0.0.1:5001/upscale",
        headers=headers,
        files={
            "image": (
                f"{file_name}.png",
                image_buffer,
                "image/png"
            )
        },
        timeout=180
    )

    response.raise_for_status()
    """
    upscaled_image = Image.open(
        BytesIO(response.content)
    ).convert("RGB")

    return upscaled_image
    """
    
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
    
