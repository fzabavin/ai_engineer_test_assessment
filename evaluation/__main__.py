"""Console entry point: ``python -m evaluation``."""

from __future__ import annotations

import asyncio
import logging
import sys

from evaluation.run_assessment import parse_args, run


def main() -> None:
    """Configure logging, parse argv and run the assessment to exit."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(levelname)s %(name)s %(message)s',
    )
    sys.exit(asyncio.run(run(parse_args(sys.argv[1:]))))


if __name__ == '__main__':
    main()
