"""CLI / stdio entry point for oscar-mcp."""

from oscar_vision.server import run_server


def main() -> None:
    run_server()


if __name__ == "__main__":
    main()
