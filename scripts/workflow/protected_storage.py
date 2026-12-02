"""Fail-closed preflight for the approved TRACE Windows storage destination."""
import argparse
import base64
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess


def configured_root():
    value = os.environ.get("TRACE_AUTHORIZED_OUTPUT_ROOT")
    if not value:
        raise PermissionError("Set TRACE_AUTHORIZED_OUTPUT_ROOT to the independently authorized storage path.")
    return Path(value)

BROAD_PRINCIPALS = {"S-1-1-0", "S-1-5-4", "S-1-5-11", "S-1-5-32-545", "S-1-5-32-546"}


def validate_acl(rules, allowed_sids):
    if not rules or not allowed_sids or BROAD_PRINCIPALS.intersection(allowed_sids):
        raise PermissionError("Restricted ACL policy is missing or authorizes a broad group")
    unexpected = {row["sid"] for row in rules if row["allow"] and row["sid"] not in allowed_sids}
    if unexpected:
        raise PermissionError("Protected root grants access to principals outside the approved ACL")


def read_acl(root):
    # Pass the validated literal path through the child process environment.
    if root != configured_root():
        raise PermissionError("Unexpected ACL location")
    command = r"""
    $ErrorActionPreference='Stop'
    $acl=Get-Acl -LiteralPath $env:TRACE_AUTHORIZED_OUTPUT_ROOT
    $rules=@($acl.GetAccessRules($true,$true,[System.Security.Principal.SecurityIdentifier]) |
       ForEach-Object { @{sid=$_.IdentityReference.Value;allow=([int]$_.AccessControlType -eq 0)} })
    ConvertTo-Json -Compress -InputObject $rules
    """
    encoded = base64.b64encode(command.encode("utf-16-le")).decode("ascii")
    environment = {key: value for key, value in os.environ.items()
                   if key.casefold() != "psmodulepath"}
    output = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                            capture_output=True, text=True, check=True, timeout=15, env=environment)
    return json.loads(output.stdout)


def protected_root(path, *, authorized, allowed_sids, minimum_free_bytes):
    if not authorized or path != configured_root() or not path.is_absolute():
        raise PermissionError("Explicit protected storage authorization is required")
    if not path.is_dir() or path.resolve(strict=True) != path:
        raise PermissionError("Protected location is absent or redirected")
    if os.name != "nt":
        raise PermissionError("The archived write preflight requires Windows NTFS ACL verification")
    for entry in (path, *path.parents):
        if entry.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise PermissionError("Protected storage path uses a reparse point")
    if minimum_free_bytes <= 0 or shutil.disk_usage(path).free < minimum_free_bytes:
        raise OSError("Protected storage capacity gate failed")
    validate_acl(read_acl(path), set(allowed_sids))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--authorized", action="store_true")
    parser.add_argument("--allowed-sid", action="append", default=[])
    parser.add_argument("--minimum-free-bytes", type=int, required=True)
    args = parser.parse_args()
    try:
        protected_root(args.root, authorized=args.authorized, allowed_sids=args.allowed_sid,
                       minimum_free_bytes=args.minimum_free_bytes)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Protected preflight failed: {error}\n")
    print("Approved root and ACL passed read-only checks")
