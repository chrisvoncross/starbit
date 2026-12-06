"""``python -m polaris.order ORDER`` runs one order once. ``--check`` reports its cost and reads no label."""

from polaris.order.run import main

if __name__ == "__main__":
    raise SystemExit(main())
