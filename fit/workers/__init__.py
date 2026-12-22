"""Detached workers and the headless job runner."""


def main(argv=None):
    from fit.workers.runner import main as run

    return run(argv)


__all__ = ["main"]
