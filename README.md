# AutoLoRA Studio

**Build a LoRA dataset for one physical object, from a coffee mug to a car.** AutoLoRA runs locally in your browser. Compare similar photos, frame the object, edit captions and export a versioned dataset with a training recipe. [Ostris AI Toolkit](https://github.com/ostris/ai-toolkit) handles GPU training and writes the `.safetensors` weights.

[Quick start](#quick-start) · [Train a LoRA](#train-with-ai-toolkit) · [Architecture and performance](docs/engineering.md) · [Contributing](CONTRIBUTING.md)

![AutoLoRA Studio framing a vintage fastback for training](docs/framing.jpg)

**No GPU required to try it.** The [practice project](docs/car-example.md) contains three AI-generated views of a fictional car and editable captions. You can go from import to a portable ZIP without downloading model weights. For a real project, use varied photos of the same physical item.

## Quick start

On **Linux or macOS**, install [uv](https://docs.astral.sh/uv/getting-started/installation/) or Python 3.11–3.13 with pip and venv. Clone the repository and launch the app.

```bash
git clone https://github.com/geldartjohn/AutoLoRA-Studio.git
cd AutoLoRA-Studio
./run.sh --open
```

You can also [download the source ZIP](https://github.com/geldartjohn/AutoLoRA-Studio/archive/refs/heads/main.zip). Extract it, open a terminal in the folder containing `run.sh`, then run `chmod +x run.sh scripts/*.sh` and `./run.sh --open`.

The first launch installs the app in `.venv`, including HEIC support. Open [127.0.0.1:7860](http://127.0.0.1:7860) if your browser doesn't open. Leave the terminal running. Press Ctrl+C there to stop.

Choose **Try car example** on the [home screen](docs/studio.jpg). Click **Next** through Select, Frame and Caption, then choose **Export dataset → ZIP** in Train. The small dataset warning is expected.

## Make your own LoRA

Use photos you have permission to train on. Start a **New project** for your own product so the practice images stay separate. For the car walkthrough, use these settings.

| Field | Car | Another product |
| --- | --- | --- |
| Name | Fastback | Trail pack |
| Object type | `car` | `backpack` |
| Trigger word | `ohwx_fastback` | `ohwx_trailpack` |
| Base model | Z-Image Turbo | Z-Image Turbo |

Choose a base model you can run for both training and generation. You can change it before exporting. Presets include Z-Image Turbo, SDXL 1.0, FLUX.1 dev and Qwen-Image.

1. **Import** — Drop a folder or choose multiple photos. Aim for 15–40 sharp photos of the same item in different places and light. For a car, cover both sides, front, rear, three-quarter views and a few details. Keep the whole car visible in most shots. Exact duplicates are skipped. Select one photo to inspect it, or select two and choose **Compare** to check sharpness side by side.
2. **Select** — Click to exclude wrong products or restore photos. If you installed [object matching](#optional-automation), select all groups showing your item. Each photo is scored against its closest selected group. Click a group again to remove it. Clear the selection to return to manual review. Similar cars can match and unusual angles can get left out.
3. **Frame** — Check the automatic crops. With object matching enabled, the crop can shift to keep a detected object in view. Drag the box or handles to keep wheels, mirrors and bumpers in frame. Use **View training image** to inspect the result. Lower the resolution if many shots need heavy upscaling.
4. **Caption** — If you have existing captions, use **Import .txt captions** first. Match by filename, such as `side.txt` for `side.jpg`. Only unambiguous matches with empty captions are filled. Otherwise, choose **Fill blank captions** to insert your trigger and object type into empty captions. Add what changes between shots, such as the angle, background and light. Leave defining details like paint color and shape for the trigger to learn. Or [generate captions](#optional-automation) and review them. For example, `A photo of ohwx_fastback car in profile beside a wooden railing, overlooking the ocean at sunset.`
5. **Train** — Choose **Review** on a warning to see the affected photos. The default sample prompts use the trigger and object type in four different scenes. Check these prompts and the base model. Keep automatic settings for a first attempt. Choose **Export dataset**. This saves a version of your crops, captions and recipe. After edits, export a new version. Unchanged crops can be reused from the last export. Choose one training route below to produce the weights.

## Train with AI Toolkit

The recipes target a **CUDA-capable NVIDIA GPU**. Use Linux for the training steps below. GPU memory estimates in the app are approximate. The first run can download tens of GB of base model files. Check the base model's license and access requirements before training. For [FLUX.1 dev](https://huggingface.co/black-forest-labs/FLUX.1-dev), request access and authenticate on the training machine.

### On the same computer

1. Install and start [AI Toolkit](https://github.com/ostris/ai-toolkit#installation). If you already use it, keep your existing install. Otherwise, run these commands in a separate terminal **outside the AutoLoRA folder** with Git installed.

   ```bash
   git clone https://github.com/ostris/ai-toolkit.git
   cd ai-toolkit
   chmod +x run_linux.sh
   ./run_linux.sh
   ```

2. Keep Toolkit and its queue worker running. In AutoLoRA, open **Settings & models → Ostris AI Toolkit**. The default address is `http://127.0.0.1:8675`. Both apps need access to the same dataset and output folders. Keep the UI private. For a password-protected Toolkit, set the same `AI_TOOLKIT_AUTH` environment variable before starting both apps. AutoLoRA only forwards it to HTTP on localhost or 127.0.0.1 at port 8675.
3. Open the project’s **Train** tab. **Send to AI Toolkit** creates a stopped job for review. **Send & train** asks for confirmation, releases the idle local caption worker and starts the GPU queue. This can also run other waiting jobs on that queue.
4. Watch progress and samples. When the job completes, choose **Download LoRA** or open the job's training output folder. Compare the final `.safetensors` with earlier checkpoints if the model copies training backgrounds.

### On another GPU machine or without the Toolkit UI

Install [AI Toolkit](https://github.com/ostris/ai-toolkit#installation) on the training machine. Download **ZIP** from Train, transfer it privately and extract it. Open a terminal **inside the extracted folder containing `recipe.yaml`**. Use Toolkit's Python interpreter, adjusting the path to your installation.

```bash
TOOLKIT="$HOME/ai-toolkit"
"$TOOLKIT/.venv/bin/python" "$TOOLKIT/run.py" ./recipe.yaml
```

If your Toolkit environment is named `venv`, use that in place of `.venv`. The ZIP includes image and text pairs, a manifest, equivalent YAML and JSON recipes, and a README. A local model override must be supplied again on this machine. Look in `output/<job-name>/` for samples and weights.

### Test the LoRA

In your image generator, load the same base model used for training, add the LoRA, then include its trigger and object type in a new prompt.

```text
A photo of ohwx_fastback car parked on a mountain road at sunrise
```

Try a few angles and compare with the LoRA disabled using the same seed. If the product changes shape, check the photos for incorrect matches or inconsistent variants. If every generation repeats a background, try an earlier checkpoint or add photos in other settings.

## Optional automation

From the AutoLoRA source folder run `./scripts/setup_ml.sh`. This installs PyTorch and Transformers in a separate `.venv-ml` environment. It takes several GB. In **Settings & models**, choose only the models you need.

- **Object matching** uses Grounding DINO and DINOv2 (about 780 MB). It can run on CPU. With the worker and models installed, new photos scan automatically. For existing projects, use **Select → Scan photos**. Use **Rescan** to add detection boxes to older scans. Manual crops are preserved.
- **Local captions** need CUDA. Select and download a vision model such as Qwen3-VL 4B (about 9 GB). Use **Preview on 3** before running the batch. Captions saved by hand are preserved unless you use **Recaption all** or **Redo**.
- **Vision server** can use an existing OpenAI-compatible vision endpoint such as Ollama or LM Studio without installing the ML worker. Select **Detect** and choose a vision model. Each request sends one training crop and the caption instructions to that server. Review the framing first. Changing the server address clears the saved API key.

## Storage and troubleshooting

- The app listens on loopback and can read local folders and launch processes. Keep it off public networks. Projects, local copies of originals, logs, settings and any optional vision API key live under `data/` in a source checkout. Protect this folder. Use `./run.sh --data-dir /path/to/storage` to change it. A wheel install uses `~/.autolora` by default.
- **Separate libraries** — If an older library uses unsupported masks, start with a fresh folder using `./run.sh --data-dir ./data/objects`. Export any edited item photos from the original app before importing them here.
- **Port in use** — Start with `./run.sh --open --port 7861`. Environment alternatives are `AUTOLORA_PORT` and `AUTOLORA_DATA_DIR`.
- **Out of GPU memory** — Close other GPU workloads, use batch size 1, try low-VRAM mode or lower Frame resolution to 768 or 512, then export again. Low-VRAM mode uses disk space to cache text embeddings. With a separate vision server, unload its model there.
- **Job stays queued** — Check the Toolkit queue worker, GPU selection and earlier jobs. Use **Start GPU queue** if the queue is stopped.
- **Sharing** — New portable ZIPs omit original filenames, local image IDs, object match scores and local checkpoint paths. They still contain your images, project name, prompts and captions. Inspect the ZIP before sharing. Toolkit keeps its own dataset and output after you delete a project in AutoLoRA.

## Engineering notes

The web process uses FastAPI, SQLite and a browser UI written in JavaScript modules. Optional PyTorch inference runs in a separate process. The [engineering guide](docs/engineering.md) covers the data flow, crop geometry, model boundaries and reproducible CPU benchmarks for [project edits](docs/engineering.md#project-editing-performance) and [exports](docs/engineering.md#reproduce-the-export-benchmark).

## Contributing and license

See [Contributing](CONTRIBUTING.md) for testing, building and reporting issues. AutoLoRA Studio is [MIT licensed](LICENSE). Model weights, training data, AI Toolkit and other dependencies have their own terms.
