#!/usr/bin/env python3
"""Static check for the quickstart compose file. No Docker runtime needed.

Run inside the export (the script works from any cwd):

    python quickstart/check_compose.py

Loads quickstart/docker-compose.yml as YAML and asserts:
  * the compose project name is feiwa-oss (containers must carry that prefix);
  * every service has a pinned image (a tag, never `latest`, a digest also
    counts) or a build context that exists in the export, with a Dockerfile
    whose COPY/ADD sources exist;
  * every published host port is one of 14000, 18080, 16333, 18300, 18400 -
    the quickstart's defaults must not collide with a running platform;
  * every ${VAR} used anywhere in the compose file is documented in
    .env.example.

Prints a per-service summary; exit 0 with `CHECK: PASS` when everything
holds, exit 1 with the problems otherwise. PyYAML is the only dependency.
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMPOSE = HERE / "docker-compose.yml"
ENV_EXAMPLE = HERE / ".env.example"

ALLOWED_PORTS = {14000, 18080, 16333, 18300, 18400}
PROJECT_NAME = "feiwa-oss"

ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::[-?][^}]*)?\}")
PORT_INTERP_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?:(-|:?)?([^}]*))?\}")


def die(problems):
    for p in problems:
        print("PROBLEM:", p)
    print("CHECK: FAIL")
    return 1


def main():
    try:
        import yaml
    except ImportError:
        print("PyYAML is required: pip install pyyaml")
        return 1
    problems = []

    raw = COMPOSE.read_text(encoding="utf-8")
    doc = yaml.safe_load(raw)
    if not isinstance(doc, dict) or "services" not in doc:
        return die(["compose file has no services block"])

    if doc.get("name") != PROJECT_NAME:
        problems.append(f"compose project name is {doc.get('name')!r}, expected {PROJECT_NAME!r} "
                        "(containers must carry that prefix)")

    # --- .env.example documentation
    env_lines = ENV_EXAMPLE.read_text(encoding="utf-8").splitlines()
    documented = set()
    for line in env_lines:
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            documented.add(line.split("=", 1)[0].strip())

    used = set(ENV_VAR_RE.findall(raw))
    undocumented = sorted(used - documented)
    if undocumented:
        problems.append("env vars used in the compose file but not documented in .env.example: "
                        + ", ".join(undocumented))

    def resolve_host_port(spec):
        """A published host port: a bare number, ${VAR} (value from
        .env.example) or ${VAR:-default} (the default)."""
        if spec.isdigit():
            return int(spec)
        m = PORT_INTERP_RE.fullmatch(spec)
        if not m:
            problems.append(f"cannot parse published host port {spec!r}")
            return None
        var, sep, default = m.group(1), m.group(2), m.group(3)
        if sep == "-":
            return int(default)
        if var not in documented:
            problems.append(f"published port var ${{{var}}} is not documented in .env.example")
            return None
        value = next(l.split("=", 1)[1].strip() for l in env_lines
                     if l.strip().startswith(var + "="))
        return int(value)

    for name, svc in doc["services"].items():
        if not isinstance(svc, dict):
            problems.append(f"service {name} is not a mapping")
            continue
        image = svc.get("image")
        build = svc.get("build")
        line_ports = []
        if image:
            # a tag (or digest) is pinned; bare names and `latest` are not
            tagpart = image.rsplit("/", 1)[-1]
            if "@" in tagpart:
                pinned = "digest"
            elif ":" in tagpart:
                pinned = tagpart.rsplit(":", 1)[1]
            else:
                pinned = "none"
            if pinned == "none":
                problems.append(f"{name}: image {image} has no tag (must be pinned)")
            elif pinned == "latest":
                problems.append(f"{name}: image {image} is pinned to `latest`")
            label = f"image {image} (pinned {pinned})"
        elif build:
            context = Path(str(build.get("context", ".")))
            if not context.is_absolute():
                context = HERE / context
            if not context.is_dir():
                problems.append(f"{name}: build context {context} does not exist in the export")
            else:
                dfname = str(build.get("dockerfile", "Dockerfile"))
                df = context / dfname
                if not df.is_file():
                    problems.append(f"{name}: dockerfile {df} does not exist")
                else:
                    for dline in df.read_text(encoding="utf-8").splitlines():
                        parts = dline.split()
                        if not parts or parts[0].upper() not in ("COPY", "ADD"):
                            continue
                        toks = [t for t in parts[1:] if not t.startswith("--")]
                        for src in toks[:-1]:
                            if src.startswith("/"):
                                continue
                            if not (context / src).exists():
                                problems.append(f"{name}: {parts[0]} source {src} "
                                                f"does not exist in the build context")
                    label = f"build {df.relative_to(context.parent)} (context ok)"
        else:
            problems.append(f"{name}: no image and no build")
            label = "no image and no build"

        ports = svc.get("ports") or []
        for p in ports:
            if isinstance(p, int):
                host = str(p)
            elif isinstance(p, str):
                host = p.rsplit(":", 1)[0]
                # an optional bind address in front: "${BIND_ADDRESS:-127.0.0.1}:${PORT:-n}"
                # or "127.0.0.1:n"; its default must be loopback (nothing on the LAN by default)
                bm = re.fullmatch(r"(\$\{[^}]*\}|[0-9.]+):(.+)", host)
                if bm:
                    bind, host = bm.group(1), bm.group(2)
                    dm = re.fullmatch(r"\$\{[A-Za-z_][A-Za-z0-9_]*:-([0-9.]+)\}", bind)
                    bind_default = dm.group(1) if dm else bind
                    if bind_default != "127.0.0.1":
                        problems.append(f"{name}: published port {p!r} binds {bind_default}, not 127.0.0.1")
                else:
                    problems.append(f"{name}: published port {p!r} has no bind address (binds every interface)")
            else:
                continue
            hp = resolve_host_port(host)
            if hp is not None:
                if hp not in ALLOWED_PORTS:
                    problems.append(f"{name}: published host port {hp} is not one of "
                                    f"{sorted(ALLOWED_PORTS)}")
                line_ports.append(f"{hp}")
        print(f"  {name:<12} {label}" + (f"  published host port {', '.join(line_ports)}" if line_ports else ""))

    if problems:
        return die(problems)
    print(f"env vars: {len(used)} used in the compose file, all documented in .env.example")
    print("published host ports: all in", ", ".join(str(p) for p in sorted(ALLOWED_PORTS)))
    print("CHECK: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
