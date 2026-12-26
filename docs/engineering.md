# How AutoLoRA works

AutoLoRA separates dataset preparation from the GPU runtime. A user can prepare a project on a laptop, take a ZIP to another machine and run training there. With a local AI Toolkit installation, the same project can submit a job directly and track its progress.

```mermaid
flowchart LR
    UI[Browser] -->|HTTP| API[FastAPI]
    API -->|Server-sent events| UI
    API --> Studio[Studio and background tasks]
    Studio --> DB[(SQLite)]
    Studio --> Files[Originals and previews]
    Studio -->|Optional| ML[Isolated PyTorch worker]
    Studio -->|Optional| VLM[Vision server]
    Studio --> Export[Versioned dataset and recipe]
    Export --> ZIP[Portable ZIP]
    Export --> Toolkit[AI Toolkit]
    Toolkit --> Weights[LoRA weights and samples]
```

## From photos to a dataset

1. **Import.** The app stages originals and JPEG previews in bounded batches. It checks file hashes before committing a row, including a second check for concurrent uploads. A perceptual hash identifies candidates for a more expensive color comparison. Manual inclusion choices take priority when duplicate groups change.
2. **Select.** Grounding DINO uses the object type to find the object. DINOv2 embeds the detected region or the full image when detection fails. Each selected group contributes a separate reference centroid. The highest similarity across those groups determines the automatic match. This preserves distinct views, such as the front and back of a car. Scores are cosine similarities, not probabilities. Two variants of a product can look alike, so check the inclusions.
3. **Frame.** Coordinates are fractions of the upright source image. The editor and renderer use the actual training dimensions, which are multiples of 64. For example, a nominal 3:2 crop at 1024 can target 1280 × 832. Using the true ratio avoids stretching the object. A detection can shift an automatic crop. Manual crops survive a rescan. Preview and export share the same encoder.
4. **Caption.** A manual caption, a matching UTF-8 text file or a vision model can supply the text. Local inference prepares one batch of crops at a time. A worker result is checked against the original edit state before it can replace a caption. Each vision request contains one training crop and the caption instructions. Matching photos stay out of that request. If a crop is missing, the app asks the user to set it in Frame.
5. **Export.** Preflight returns the IDs of affected images so a warning can open a focused review. Each version records the dataset and effective training settings. A caption edit changes the dataset fingerprint but leaves the render key valid. AutoLoRA copies an unchanged crop from the last version, verifies its SHA-256 digest and falls back to rendering if verification fails. Independent copies cost disk space and allow earlier versions to remain usable.

The object type field catches common category mistakes. It does not verify the contents of a photo. Review each item before training.

SQLite stores project state, image metadata, embeddings, task history and export records. Image bytes stay on disk. A bounded event queue lets the browser follow long tasks. When a tab falls behind, it reconnects and reloads project state. The local service has access to folders and processes. Run it only on a trusted machine.

## Reproduce the export benchmark

From the checkout, after setup, run

```bash
.venv/bin/python scripts/benchmark_export.py --runs 7
```

Each pair starts with a temporary project containing the three bundled photos, exports three 1280 × 832 PNGs, changes one caption and exports again. The script requires zero reused crops in the first export and three verified reuses in the second. It times the export operation, including the database write, and reports the median for each case. Import, ZIP compression, model loading, network calls and GPU training are outside the timed section.

On one Linux workstation with a Ryzen 7 9700X and Python 3.13.15, two seven-pair runs gave these medians.

| Run | Fresh export | One caption changed |
| --- | ---: | ---: |
| 1 | 231.1 ms | 8.3 ms |
| 2 | 145.7 ms | 3.9 ms |

This small, warm-cache example illustrates the cost of avoiding a second decode, resize and PNG encode. Results depend on CPU load, storage, image dimensions, format and how many crops change. It does not measure training speed or model quality.

## Verification boundaries

- Run the [test suite](../CONTRIBUTING.md) for synthetic-image, API, browser, simulated worker and mocked queue coverage. CI also installs the built wheel outside the checkout.
- In a CPU run with the bundled example, Grounding DINO detected all three cars and DINOv2 grouped the side and rear views separately from the front. At 0.75 strictness, selecting the two-photo group kept two views. Selecting both groups kept all three. This is a functional check on one synthetic object, not an accuracy estimate.
- The portable YAML and JSON recipes for all four presets passed offline configuration loading and validation with AI Toolkit [73c84b0](https://github.com/ostris/ai-toolkit/tree/73c84b091dd0f5647fc6a4b59122a2efc1c8147b). Runtime compatibility still depends on the Toolkit revision, model access, quantization support and GPU.
- For an actual training check, follow the [short GPU procedure](../CONTRIBUTING.md#training-compatibility-check). Compare shape, materials and markings on prompts and viewpoints absent from training. Keep the base model, seed and generation settings fixed when comparing checkpoints.
