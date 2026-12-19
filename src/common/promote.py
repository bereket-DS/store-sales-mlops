"""Mark the champion: the registered version with the lowest rmsle_val.

    python -m src.common.promote            # show every version and who WOULD be champion
    python -m src.common.promote --apply    # move the champion mark on DagsHub

Run it after anyone saves a new best model (src/common/registry.py). Then
POST /reload on the team app (src/common/api.py), or restart it, to serve the new champion.

The mark is the registry alias @champion. If the DagsHub server does not
accept aliases, the script says so and uses a version tag champion=true
instead; load_champion() reads either.
"""

from __future__ import annotations

import argparse
import logging

from src.common.registry import CHAMPION, REGISTERED_MODEL, connect, pick_champion

log = logging.getLogger("store_sales.promote")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default=REGISTERED_MODEL)
    parser.add_argument("--apply", action="store_true", help="really move the mark (default: show only)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

    connect()
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    client = MlflowClient()
    versions = sorted(client.search_model_versions(f"name='{args.name}'"), key=lambda v: int(v.version))
    if not versions:
        raise SystemExit(f"{args.name} has no versions yet - save a model with src/common/registry.py")
    best = pick_champion(versions)
    if best is None:
        raise SystemExit(f"no version of {args.name} has an rmsle_val tag")

    print(f"{args.name}:")
    for v in versions:
        mark = "  <- champion (lowest rmsle_val)" if v.version == best.version else ""
        print(f"  version {v.version:>3}  {v.tags.get('author', '?'):<8}  "
              f"rmsle_val {v.tags.get('rmsle_val', 'none'):<8}{mark}")
    if not args.apply:
        print("show only - add --apply to mark it on DagsHub")
        return

    try:
        client.set_registered_model_alias(args.name, CHAMPION, best.version)
        print(f"alias @{CHAMPION} -> version {best.version}")
    except MlflowException as err:
        log.warning("server refused the alias (%s) - using the version tag %s=true instead", err, CHAMPION)
        for v in versions:
            if v.version != best.version and v.tags.get(CHAMPION) == "true":
                client.delete_model_version_tag(args.name, v.version, CHAMPION)
        client.set_model_version_tag(args.name, best.version, CHAMPION, "true")
        print(f"tag {CHAMPION}=true -> version {best.version}")


if __name__ == "__main__":
    main()
