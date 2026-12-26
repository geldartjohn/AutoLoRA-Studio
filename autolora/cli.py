"""Command-line launcher: ``python -m autolora`` or the ``autolora`` script."""
import argparse
import os


def main():
    parser = argparse.ArgumentParser(description="AutoLoRA Studio — local LoRA datasets for objects and vehicles")
    parser.add_argument("--port", type=int, default=int(os.environ.get("AUTOLORA_PORT", "7860")))
    parser.add_argument("--data-dir", help="Where projects and models are stored (./data in a checkout, ~/.autolora when installed)")
    parser.add_argument("--reload", action="store_true", help="Auto-reload on code changes (development)")
    args = parser.parse_args()
    if args.data_dir:
        os.environ["AUTOLORA_DATA_DIR"] = args.data_dir
    import uvicorn

    # Loopback only: the studio reads local folders and controls local runtimes.
    uvicorn.run("autolora.app:app", host="127.0.0.1", port=args.port, reload=args.reload,
                log_level="warning", timeout_graceful_shutdown=3)


if __name__ == "__main__":
    main()
