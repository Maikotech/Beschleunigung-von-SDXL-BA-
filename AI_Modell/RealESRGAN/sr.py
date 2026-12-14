try:
    from torchvision.transforms.functional_tensor import rgb_to_grayscale
except ImportError:
    from torchvision.transforms.functional import rgb_to_grayscale

#import torchvision.transforms.functional.to_tensor
import sys
import cv2
import os
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer
import flask
import requests
from io import BytesIO
from PIL import Image
from pathlib import Path
import numpy as np
import torch
import time
from flask import Flask, request, jsonify, send_file
from torch.profiler import profile, record_function, ProfilerActivity


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from DB.db import sqlite_handler


#import safetensors
#import safetensors.torch
output_root = Path(__file__).resolve().parent

#SR
model = RRDBNet(
    num_in_ch=3,
    num_out_ch=3,
    num_feat=64,
    num_block=23,
    num_grow_ch=32,
    scale=4
    )

upsampler = RealESRGANer(
    scale=4,
    model_path="./weights/RealESRGAN_x4plus.pth",
    model=model,
    tile=256,
    tile_pad=10,
    pre_pad=0,
    half=True,
    gpu_id=0
)
print("Real-ESRGAN successfully loaded")

app = Flask(__name__)
app.logger.addHandler(sqlite_handler)
app.logger.setLevel("INFO")

app.logger.info("...Starte Messreihe...")

device = torch.device("cuda")

@app.route("/upscale", methods=["POST"])
def upscale():

    app.logger.info("Received /upscale request")
    print("Daten werden an DB übermittelt")
    
    if "image" not in request.files:
        return {"error": "No image received"}, 400

    image = Image.open(
        request.files["image"].stream
    ).convert("RGB")

    

    # PIL RGB -> OpenCV BGR
    img_bgr = cv2.cvtColor(
        np.array(image),
        cv2.COLOR_RGB2BGR
    )
   
    with profile(activities=[ProfilerActivity.CPU, 
    ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True) as prof:
        torch.cuda.synchronize("cuda")
        esrgan_start = time.perf_counter_ns()
        with torch.inference_mode():
            output, _ = upsampler.enhance(
                img_bgr,
                outscale=4
            )
        torch.cuda.synchronize("cuda")
        esrgan_time = (time.perf_counter_ns() - esrgan_start) / 1_000_000
    app.logger.info(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))
    # OpenCV BGR -> PIL RGB
    output_rgb = cv2.cvtColor(
        output,
        cv2.COLOR_BGR2RGB
    )

    final_image = Image.fromarray(output_rgb)

    print(f"Real-ESRGAN Inference Time: {esrgan_time:.2f} ms")
    app.logger.info(f"Real-ESRGAN Inference Time: {esrgan_time:.2f} ms")
    run_id = request.headers.get("X-Run-ID")
    safe_run_id = "".join(
        char if char.isalnum() or char in "._-" else "_"
        for char in run_id
    ) if run_id else "unknown"
    output_folder = output_root / f"Skalierte_Bilder_{safe_run_id}"
    output_folder.mkdir(parents=True, exist_ok=True)
    # Dateinamen sauber ableiten (z. B. aus übergebenem Dateinamen oder Fallback)
    input_filename = request.files["image"].filename 
    base_name = Path(input_filename).stem if input_filename else "image" 
    output_path = output_folder / f"{base_name}_upscaled.png"
    final_image.save(output_path, format="PNG")

    print(f"Upscaled image saved: {output_path}")

    return "", 204

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001)
