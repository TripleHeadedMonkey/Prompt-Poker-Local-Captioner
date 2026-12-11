# Prompt Poker Local Captioner

A Windows captioning application that reproduces the tested local Qwen image-captioning workflow: one model request, a structured Prompt Poker-style text caption, optional full-resolution text-region inspection, and local Kandinsky enlargement. Nothing in this project requires a cloud inference API. Models are downloaded from their publishers only during installation.

## What it does

1. Optionally scans the image locally for likely text using EasyOCR's CRAFT detector, without using its guessed text as a caption. Text crops are enabled by default.
2. Optionally scans a 768-pixel copy for faces and maps detected boxes back to the original. Face crops are enabled by default; detection can miss faces or produce false positives.
3. Sends the main image and the selected face crops and up to four text-region crops to Qwen in **one request**. Small crops are enlarged by Kandinsky ImageSR 2.0 Q8 at creativity 0, then limited to 768 pixels for the detail view. Larger crops are reduced to 768 pixels. All crops originate from the full-resolution source.
4. Writes a Prompt Poker-style caption with the supplied field instructions. Obvious process/check sections, duplicate complete captions and a few recurring absence notices are removed locally.
5. Captions individual images or a folder, processing images one at a time. Existing files are **never overwritten**.

This is a single-pass, Prompt Poker-**style** implementation. It does not claim to execute every stage, rule gate, evidence ledger or validator in the separate Prompt Poker skill. The text detector can miss lettering or flag non-text. Kandinsky can invent or change tiny details, and Qwen can misread or hallucinate. Review important text against the original image.

## Requirements

- Windows 10/11, 64-bit, Python **3.12** with the `py` launcher, and an NVIDIA CUDA-capable GPU with a current driver (CUDA 13.x requires driver 580 or newer).
- This exact configuration was tested on an RTX 3090 with 24 GB VRAM and 64 GB system RAM. Other systems, particularly GPUs with less memory, are **not yet validated**. The current server settings offload the model to GPU and may not fit smaller cards.
- A fast SSD and substantial free space. The Qwen shards total about 24 GB, the vision projector about 0.9 GB, Kandinsky weights about 4.24 GB plus supporting files, and Python/CUDA environments and runtime require additional space. Allow at least 60 GB when downloading everything.
- Internet access during installation. Models and dependencies are not bundled. Their publishers' terms apply.

## Install

1. Download or clone this repository to a location you control, preferably on the drive where you want the Python environments stored.
2. Double-click **Install.bat**. Enter the drive/folder for downloaded model and runtime files when prompted.
3. For each component, choose whether you already have the tested version. If yes, provide its local path; if no, the installer downloads it. Qwen's two shards must share one folder and retain their original names.
4. The installer verifies the exact Qwen shards, projector, and Kandinsky Q8 weight file against SHA-256 checksums. It installs isolated Python environments and the local detector. Existing model files are read, not overwritten.
5. Double-click **Start-Captioner.bat**, select an image, and start. Its caption is saved beside the image using the same base name (for example, `XYZ.png` becomes `XYZ.txt`). Existing files are never overwritten. The model can take a few minutes to load; the first Kandinsky load can be longer. Keep the caption window open for repeated use so Kandinsky can be reused.

Face crops and text crops can be toggled separately. Both are enabled by default and may increase processing time. The main image defaults to **0.589824 megapixels** (the area of 768 × 768), preserves aspect ratio, and is never enlarged. Enter another megapixel budget or select **Use full-size image**. Crop extraction still uses the original image. Larger inputs may take longer and use more memory.

For a batch, select **Caption a folder** and choose the image folder. Tick **Include images in subfolders** to also scan nested folders. Captions are saved beside their images, using the image's base name with a `.txt` extension. Existing caption files are skipped, including images sharing the same base name within a folder. JPEG, PNG and WebP images are processed one at a time. The model server, text detector and upscaler (when needed) are reused while the window remains open; Qwen may still load model components on demand. The window reports progress, skipped files and failures. Keep it open until the batch finishes; if interrupted, rerun it to skip captions already saved.

During each image, the window shows the current stage and elapsed time, including text scanning, upscaler loading and enlargement when needed, and caption writing. Batches also show a rough remaining-time estimate based on completed captions. Startup and image complexity make times vary.

Press **Cancel** to stop after the current step finishes. The current image is not saved if cancellation happens before its caption is written; captions already saved remain in place. Restarting the folder skips existing captions. A model step already in progress can take some time to finish.

If a matching Qwen server with vision is already listening on `127.0.0.1:8081`, the launcher reuses it. If that port belongs to a different server, it stops and asks you to free the port. The launcher stops only the server process it started when the caption window closes. The app does not expose the server to your network.

## Reproducibility

The installer pins the model repository revisions, model checksums, tested llama.cpp build, prompt, output settings, text-detector version, and main numerical package versions. These make the setup comparable; they do **not** guarantee identical wording, detections or images across different GPU hardware, drivers, library versions, or repeated runs. The caption model uses temperature 0.2. The current profile reflects the originating setup, including its visual subject descriptors. These are model-generated appearance descriptions, not verified identity information.

The originating tests used a local NVIDIA system and a small number of images, including one lettering example; they are not a general accuracy benchmark. `caption-format.txt` is the user-editable caption prompt. Image resizing and the model's own vision processing mean that providing the original image does not guarantee every original pixel is analyzed.

## Privacy and files

Images are sent to a local server. The text detector and upscaler run locally. The installer downloads public software and model files from GitHub, Hugging Face and PyPI; those services receive ordinary download requests. The app does not upload captions or images. It creates temporary text-region crops under the selected data directory and removes them when the upscaler shuts down. `config.json`, model files, images, and local data are excluded from Git.

## Troubleshooting

- **GPU memory error:** close competing GPU workloads. This project has not been tested on 8 GB cards and does not implement the Reddit post's expert-cache settings.
- **Model server did not start:** inspect `llama-server.log` in the chosen data directory. Check your NVIDIA driver, local model paths, available GPU/RAM and port 8081.
- **Detector or Kandinsky file missing:** rerun Install.bat and choose the correct paths. The F16 projector and both Qwen shards are required.
- **First upscaling request is slow:** Kandinsky loads a multi-gigabyte model. Keep the captioner open to reuse it.
- **Inaccurate text:** inspect the original yourself. The automatic detector and generative upscaler cannot guarantee exact transcription.
- **Install was interrupted:** rerun the installer; Hugging Face downloads can resume. Previously completed model files are checksum-verified.

## Components

- [AtomicChat Qwen4-35B-A3B Uncensored GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF), Apache-2.0; `AD-IQ2_XS` two-shard build and F16 vision projector.
- [llama.cpp](https://github.com/ggml-org/llama.cpp), MIT; official Windows CUDA 12.4 b12973 binary.
- [EasyOCR](https://github.com/JaidedAI/EasyOCR), Apache-2.0, and its detector weights.
- [Ultralytics](https://github.com/ultralytics/ultralytics), AGPL-3.0 (or its commercial terms), and the [Bingsu face detector](https://huggingface.co/Bingsu/adetailer); these components have their own licenses and terms.
- [Kandinsky ImageSR 2.0 GGUF](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF), MIT; Q8 weights and accompanying VAE.
- [PyTorch](https://pytorch.org/) and their respective dependencies and licenses.

Check upstream model cards and licenses before redistribution or commercial use. This repository contains neither model weights nor example user images.
