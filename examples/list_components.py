"""List component capabilities without importing PyTorch or optional kernels."""
from __future__ import annotations

import argparse
import json

from tierweave.modeling.gpt import COMPONENT_MODES, list_components


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("embedding", "attention", "mlp", "norm", "head"))
    parser.add_argument("--mode", choices=COMPONENT_MODES)
    parser.add_argument("--input-dtype", help="Match the forward activation input dtype")
    parser.add_argument("--output-dtype", help="Match the forward activation output dtype")
    parser.add_argument("--weight-dtype", help="Match the forward weight dtype")
    parser.add_argument("--json", action="store_true", help="Include every declared property as JSON")
    args = parser.parse_args()
    entries = list_components(args.kind, mode=args.mode, input_dtype=args.input_dtype,
                              output_dtype=args.output_dtype, weight_dtype=args.weight_dtype)
    if args.json:
        print(json.dumps([info.to_dict() for info in entries], indent=2))
    else:
        print(f"{'COMPONENT':<29} {'BACKEND':<17} {'MODES':<26} {'CONTRACTS':<10} GROUPS")
        for info in entries:
            count = "unknown" if info.contracts is None else str(len(info.contracts))
            groups = ("unknown" if info.contracts is None else
                      ",".join(sorted({comm.group for contract in info.contracts
                                       for comm in contract.communication})) or "local")
            print(f"{info.kind + '/' + info.name:<29} {info.backend:<17} "
                  f"{','.join(info.modes):<26} {count:<10} {groups}")


if __name__ == "__main__":
    main()
