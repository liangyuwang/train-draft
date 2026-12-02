"""List component capabilities without importing PyTorch or optional kernels."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json

from tierweave.modeling.gpt import COMPONENT_MODES, list_components


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("embedding", "attention", "mlp", "norm", "head"))
    parser.add_argument("--mode", choices=COMPONENT_MODES)
    parser.add_argument("--json", action="store_true", help="Include every declared property as JSON")
    args = parser.parse_args()
    entries = list_components(args.kind, mode=args.mode)
    if args.json:
        print(json.dumps([asdict(info) for info in entries], indent=2))
    else:
        print(f"{'COMPONENT':<29} {'BACKEND':<13} {'MODES':<26} DEPENDENCIES")
        for info in entries:
            print(f"{info.kind + '/' + info.name:<29} {info.backend:<13} "
                  f"{','.join(info.modes):<26} {','.join(info.dependencies) or '-'}")


if __name__ == "__main__":
    main()
