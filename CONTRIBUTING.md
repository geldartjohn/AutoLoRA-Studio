# Contributing to AutoLoRA Studio

Use Python 3.11–3.13. From a checkout, install the app and test dependencies and run the offline suite.

```bash
./scripts/setup.sh
.venv/bin/python -m pytest -q
./run.sh --reload --data-dir ./data/dev
```

The tests use temporary projects, generated fixtures, a simulated caption worker and a fake Toolkit API. No GPU, model weights or external accounts are needed. To include the desktop and mobile browser flows, install Chrome and run

```bash
uv run --locked --extra dev --extra heic --with playwright python -m pytest -q
```

Playwright launches a temporary loopback server and browser profile. The tests cover project setup, comparison, object matching, editing, review links, text sidecars, navigation, deletion and ZIP contents. With pip, install `playwright` in your test environment and run pytest. The browser module skips when Playwright is absent. On a machine with Playwright’s bundled Chromium installed, use `AUTOLORA_TEST_BROWSER=chromium`.

## Code map

See the [engineering guide](docs/engineering.md) for design decisions, data boundaries and benchmarking.

- The FastAPI routes live in `autolora/app.py`. Project operations and SQLite persistence live in `studio.py` and `db.py`.
- `autolora/captions/worker.py` runs in a separate Python environment. Keep heavy ML imports out of the web process.
- `autolora/recipe.py` builds versioned training exports. `autolora/toolkit.py` integrates with the Toolkit UI.
- The browser uses plain JavaScript modules and CSS under `static/`. There is no frontend build step.

Include a focused regression test with fixes. Run `uvx ruff@0.17.8 check autolora scripts tests` for the same Python checks as CI. Run `uv build` to produce the source archive and wheel. CI checks installation outside the checkout as well as tests and script syntax.

When reporting a problem, include the OS, Python version, step, base model, and GPU if relevant. Include the smallest reproducible example you can share. Remove personal paths, credentials and private images from logs or screenshots. Use the bundled car example when possible. Report sensitive security issues privately to the maintainer. Never commit local data, training weights, exports, keys or model caches.

## Training compatibility check

The portable Z-Image Turbo recipe was smoke-tested with AI Toolkit [73c84b0](https://github.com/ostris/ai-toolkit/tree/73c84b091dd0f5647fc6a4b59122a2efc1c8147b) on Linux and an NVIDIA RTX 4060 Ti (16 GB). To reproduce a short pipeline check, export the example at 512 px with rank 8, batch size 1 and one sample prompt. In a disposable extracted copy, set `train.steps` to 2 in the YAML and run the CLI instructions in the README. Check that sample images and a nonempty final LoRA appear under `output/`. This checks the training pipeline only. It takes a larger dataset and a full run to evaluate how accurately the LoRA reproduces the product.
