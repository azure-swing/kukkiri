"""Allow running ``python -m tpu ...`` directly from the repository root."""

from tpu.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
