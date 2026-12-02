"""Private JSON worker for model conversion (docs/01-dependencies section 16).

Run only with the converter environment's Python. No framework or simulation
module is imported here, so its OpenUSD provider cannot enter the parent process.
"""
from __future__ import annotations

import contextlib
import importlib
import importlib.metadata as metadata
import json
import sys

RESULT_PREFIX = "OSL_CONVERTER_RESULT="


def dependency_errors() -> list[str]:
    """Check the worker's real installed dependency closure."""
    from packaging.requirements import Requirement
    errors = []
    for dist in metadata.distributions():
        for value in dist.requires or ():
            requirement = Requirement(value)
            if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
                continue
            try:
                version = metadata.version(requirement.name)
            except metadata.PackageNotFoundError:
                errors.append(f"{dist.metadata['Name']} requires {requirement}, but it is missing")
                continue
            if requirement.specifier and not requirement.specifier.contains(version):
                errors.append(f"{dist.metadata['Name']} requires {requirement}, but {version} is installed")
    return errors


def probe(request: dict) -> dict:
    """Report metadata and actual declared imports in this interpreter."""
    result = {}
    closure = "; ".join(dependency_errors())
    for pin in request["pins"]:
        try:
            version = metadata.version(pin["dist"])
        except metadata.PackageNotFoundError:
            version = None
        error = closure
        features = {}
        if request["deep"]:
            try:
                for name in pin["imports"]:
                    importlib.import_module(name)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            for feature in pin["features"]:
                target = feature["module"]
                if feature["attribute"]:
                    target += "." + feature["attribute"]
                try:
                    value = importlib.import_module(feature["module"])
                    for attribute in feature["attribute"].split("."):
                        if attribute:
                            value = getattr(value, attribute)
                    features[target] = None
                except Exception as exc:
                    features[target] = f"{type(exc).__name__}: {exc}"
        result[pin["dist"]] = {
            "version": version, "installed": version is not None,
            "importable": not error, "import_error": error, "features": features,
        }
    return result


def convert(request: dict) -> dict:
    """Write USD output; only its filename crosses the process boundary."""
    modules = {"urdf": "urdf_usd_converter", "mjcf": "mujoco_usd_converter"}
    converter = importlib.import_module(modules[request["format"]]).Converter
    output = converter(comment=request["comment"]).convert(request["source"], request["output"])
    return {"path": getattr(output, "authoredPath", None) or str(output)}


def main() -> int:
    try:
        request = json.load(sys.stdin)
        with contextlib.redirect_stdout(sys.stderr):
            if request["operation"] == "probe":
                result = probe(request)
            elif request["operation"] == "convert":
                result = convert(request)
            else:
                raise ValueError(f"unknown operation: {request['operation']}")
        response = {"ok": True, "result": result}
        code = 0
    except Exception as exc:
        response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        code = 1
    print(RESULT_PREFIX + json.dumps(response), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
