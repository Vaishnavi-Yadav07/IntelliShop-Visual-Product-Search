"""Create a portable index from a directory of local product images."""
import argparse
from pathlib import Path
from search_index import build_catalog

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=Path("catalog"))
    parser.add_argument("--output", type=Path, default=Path("catalog_index.npz"))
    parser.add_argument("--mode", choices=["histogram", "resnet50"], default="histogram")
    args = parser.parse_args()
    count = build_catalog(args.catalog, args.output, args.mode)
    print(f"Indexed {count} products with {args.mode}: {args.output}")
