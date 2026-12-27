#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""One isolated, loopback-only resident test. No access to the normal profile."""

import argparse
import base64
import contextlib
import http.client
import json
import re
import secrets
import socket
import struct
import subprocess
import tempfile
import threading
import time
import urllib.parse
import zlib
from pathlib import Path

G = 2**30


def sysctl(name):
    return int(subprocess.check_output(["/usr/sbin/sysctl", "-n", name], text=True))


def used():
    s = subprocess.check_output(["/usr/bin/vm_stat"], text=True)
    p = int(re.search(r"page size of (\d+)", s).group(1))
    d = {
        k: int(v) * p / G
        for k, v in re.findall(r"^([\w -]+):\s+(\d+)\.", s, re.MULTILINE)
    }
    return sum(
        d[x]
        for x in ["Pages wired down", "Anonymous pages", "Pages occupied by compressor"]
    )


def pressure():
    return sysctl("kern.memorystatus_vm_pressure_level")


def fingerprint(root):
    return {
        str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in root.rglob("*")
        if p.is_file()
    }


def png(rgb):
    def chunk(kind, payload):
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload))
        )

    data = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 112, 112, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress((b"\0" + bytes(rgb) * 112) * 112))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(data).decode()


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def run(
    app,
    root,
    temp,
    mtp,
    bench,
    cached,
    depth,
    results,
    long_prompt=False,
    extra_prompt=False,
):
    cap = sysctl("hw.memsize") / G
    start = used()
    # Check the selected catalog before committing a large amount of memory.
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
    from ling_jang import draft_config, target_config

    cfg = target_config(root)
    if mtp:
        draft_config(root)
    weight = sum(p.stat().st_size for p in root.glob("model-*.safetensors")) / G
    if mtp:
        weight += (root / "dspark/dspark.safetensors").stat().st_size / G
    storage = cfg.get("local_build", {}).get("scampi_storage")
    # Budget all reconstructed guard words and empty correction shapes, even
    # when a broadcast view ends up using less memory.
    if storage == "scampi-guard-v1":
        weight += 28 * 17 / 1024
    elif storage == "scampi-guard-v2":
        weight += (43 * 17 + 16 * 2.5) / 1024
    else:
        require(storage is None, "Unexpected Scampi storage layout")
    need = weight + (22 if long_prompt else 13)
    print(
        f"Before {start:.2f} GiB used of {cap:.0f}, reserve and weights {need:.2f}, pressure {pressure()}",
        flush=True,
    )
    require(
        pressure() == 1 and start + need < cap and 197 < weight < 210,
        "insufficient memory or unexpected model",
    )
    require(
        (app / "Contents/Resources/oMLX-Model-Patcher.json").is_file(),
        "Need a patched app",
    )
    before = fingerprint(root)

    print("Test folder", temp, flush=True)
    home = temp / "home"
    profile = temp / "profile"
    lib = temp / "models"
    for p in (home, profile, lib, temp / "tmp"):
        p.mkdir(mode=0o700)
    name = root.name
    (lib / name).symlink_to(root, target_is_directory=True)
    key = secrets.token_urlsafe(32)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cfg = {
        "version": "1.0",
        "auth": {"api_key": key, "allow_unauthenticated_inference": False},
        "server": {"host": "127.0.0.1", "port": port},
        "model": {"model_dirs": [str(lib)], "single_model_mode": True},
        "scheduler": {"max_concurrent_requests": 8 if cached else 1},
        "cache": {
            "enabled": cached,
            "ssd_cache_dir": str(profile / "cache"),
            "ssd_cache_max_size": "3GB",
        },
        "memory": {
            "prefill_memory_guard": True,
            "memory_guard_tier": "custom",
            "memory_guard_custom_ceiling_gb": 240.0,
        },
        "logging": {"save_to_disk": True},
    }
    mcfg = {
        "version": 4,
        "models": {
            name: {
                "enable_thinking": False,
                "max_context_window": 65536 if long_prompt else 8192,
                "max_tokens": 512,
                "force_sampling": False,
                "is_pinned": False,
                "trust_remote_code": False,
                "skip_vision_encoder": False,
                "mtp_enabled": mtp,
                "vlm_mtp_enabled": False,
                "dflash_enabled": False,
                "moe_expert_offload_enabled": False,
                "repetition_penalty": 1.0,
                "turboquant_kv_enabled": False,
            }
        },
    }
    if depth:
        mcfg["models"][name]["mtp_adaptive_max_depth"] = depth
    for file, data in [("settings.json", cfg), ("model_settings.json", mcfg)]:
        (profile / file).write_text(json.dumps(data))
        (profile / file).chmod(0o600)
    env = {
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(home),
        "TMPDIR": str(temp / "tmp") + "/",
        "OMLX_BASE_PATH": str(profile),
        "HF_HOME": str(home / "hf"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "LANG": "en_US.UTF-8",
    }
    log = temp / "server.log"
    finish = threading.Event()
    peak = start
    guard = []

    def watch(proc):
        nonlocal peak
        next_report = time.monotonic() + 12
        while not finish.wait(0.7) and proc.poll() is None:
            try:
                mem = used()
                high = pressure()
                peak = max(peak, mem)
                if time.monotonic() > next_report:
                    print(f"System in use {mem:.1f} GiB, pressure {high}", flush=True)
                    next_report = time.monotonic() + 12
                if mem <= cap - 8 and high == 1:
                    continue
                reason = f"used {mem:.1f}, pressure {high}"
            except Exception as e:  # noqa: BLE001  Fail closed if the guard cannot read pressure.
                reason = str(e)
            guard.append(reason)
            print("Memory guard stopped isolated test", reason, flush=True)
            proc.terminate()
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                proc.kill()
            return

    def request(path, body=None, auth=True, *, cancel=False):
        headers = {"Content-Type": "application/json"}
        if auth:
            headers["Authorization"] = "Bearer " + key
        with contextlib.closing(
            http.client.HTTPConnection("127.0.0.1", port, timeout=300)
        ) as h:
            h.request(
                "GET" if body is None else "POST",
                path,
                body=None if body is None else json.dumps(body),
                headers=headers,
            )
            r = h.getresponse()
            if cancel and r.status == 200:
                for line in r:
                    if line.startswith(b"data: {") and b'"content"' in line:
                        r.close()
                        return 200, "cancelled"
            return r.status, r.read().decode().replace(key, "[redacted]")

    def ok(path, body=None, **kw):
        code, raw = request(path, body, **kw)
        if code != 200:
            raise RuntimeError(code, raw[:500])
        return raw

    samples = {}
    server_memory = {}

    def capture_memory(label):
        status = json.loads(ok("/api/status"))
        ceiling = status.get("model_memory_max")
        active = status.get("model_memory_used")
        require(
            isinstance(ceiling, int) and 0 < ceiling <= 240 * G,
            f"Unexpected live memory ceiling {ceiling}",
        )
        server_memory[label] = {
            "effective_ceiling_bytes": ceiling,
            "loaded_model_bytes": active,
            "max_concurrent_requests": cfg["scheduler"]["max_concurrent_requests"],
        }
        print(label, "active guard ceiling GiB", ceiling / G, flush=True)

    def chat(label, prompt, tokens=24, stream=False, expect=None, **extras):
        messages = (
            prompt
            if isinstance(prompt, list)
            else [{"role": "user", "content": prompt}]
        )
        body = {
            "model": name,
            "temperature": 0,
            "top_p": 1,
            "repetition_penalty": 1,
            "max_tokens": tokens,
            "stream": stream,
            "messages": messages,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        body.update(extras)
        t = time.monotonic()
        payload = ok("/v1/chat/completions", body)
        elapsed = time.monotonic() - t
        if stream:
            events = [
                json.loads(line[6:])
                for line in payload.splitlines()
                if line.startswith("data: {")
            ]
            require(
                "[DONE]" in payload
                and len(events) > 1
                and all("error" not in ev for ev in events),
                "stream terminated unexpectedly",
            )
            msg = {
                "content": "".join(
                    (c.get("delta") or {}).get("content") or ""
                    for ev in events
                    for c in ev.get("choices", [])
                )
            }
            usage = next(
                (e.get("usage") for e in reversed(events) if e.get("usage")), {}
            )
        else:
            result = json.loads(payload)
            require(
                "error" not in result and result.get("choices"),
                "bad chat response " + payload[:180],
            )
            msg = result["choices"][0]["message"]
            usage = result.get("usage", {})
        text = msg.get("content") or ""
        print(
            label,
            round(elapsed, 3),
            "s",
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
            repr(text[:150]),
            "tools",
            str(msg.get("tool_calls", ""))[:220],
            flush=True,
        )
        samples[label] = {"seconds": round(elapsed, 4), "usage": usage, "message": msg}
        if (
            usage.get("generation_tokens_per_second")
            and usage.get("completion_tokens") == 128
        ):
            print(
                label,
                "decode rate",
                usage["generation_tokens_per_second"],
                "tokens/s",
                flush=True,
            )
        if expect is not None:
            require(
                expect in text.strip().lower(), f"{label}: wrong result {text[:150]!r}"
            )
        return msg

    with log.open("w") as f:
        proc = subprocess.Popen(
            [
                str(app / "Contents/MacOS/omlx-cli"),
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--base-path",
                str(profile),
                "--model-dir",
                str(lib),
            ],
            env=env,
            cwd=temp,
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
        )
        thread = threading.Thread(target=watch, args=(proc,), daemon=True)
        thread.start()
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError("server exited", proc.returncode)
                try:
                    status, payload = request("/v1/models")
                except (
                    ConnectionRefusedError,
                    ConnectionResetError,
                    http.client.RemoteDisconnected,
                ):
                    time.sleep(0.5)
                    continue
                if status == 200:
                    break
                raise AssertionError((status, payload[:150]))
            else:
                raise TimeoutError("startup")
            models = json.loads(payload)["data"]
            require(
                [m["id"] for m in models] == [name],
                "unexpected models " + str([m["id"] for m in models]),
            )
            status, _ = request("/v1/models", auth=False)
            require(status in (401, 403), "Unauthenticated models endpoint")
            print(
                "Isolated authenticated model list passed", name, "MTP", mtp, flush=True
            )
            base = "/v1/models/" + urllib.parse.quote(name, safe="")
            require(
                pressure() == 1 and used() + need < cap, "insufficient memory at load"
            )
            t = time.monotonic()
            ok(base + "/load", {})
            load_seconds = round(time.monotonic() - t, 3)
            after_load = round(used(), 2)
            capture_memory("loaded")
            print(
                f"Loaded in {time.monotonic() - t:.2f}s. System footprint {used():.2f} GiB.",
                flush=True,
            )
            logdata = (profile / "logs" / "server.log").read_text()
            observed = [
                row.split(" - INFO - ")[-1]
                for row in logdata.splitlines()
                if "JANGHT loaded 70/70 shards" in row or "Loaded model: " in row
            ]
            for row in observed:
                print(row, flush=True)
            for marker, expected in [
                ("bundled DSpark", mtp),
                ("DSpark JANGT 2-bit ready", mtp),
                ("JANGHT target ready", True),
                ("VLMBatchedEngine loaded", True),
            ]:
                require(
                    (marker in logdata) == expected, "unexpected log marker " + marker
                )
            chat(
                "math", "What is 17 + 25? Reply with just the number.", 16, expect="42"
            )
            chat(
                "stream",
                "Print the first ten positive even integers separated by commas. No explanation.",
                64,
                True,
                expect="20",
            )
            chat(
                "followup",
                [
                    {
                        "role": "user",
                        "content": "The vault marker is TANGERINE. Remember it.",
                    },
                    {"role": "assistant", "content": "Understood."},
                    {
                        "role": "user",
                        "content": "What was the marker? Reply with that word only.",
                    },
                ],
                16,
                expect="tangerine",
            )
            for color, rgb in [("red", (255, 0, 0)), ("blue", (0, 0, 255))]:
                chat(
                    color,
                    [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": png(rgb)}},
                                {
                                    "type": "text",
                                    "text": "What single color fills this picture? Reply with only the color name in English.",
                                },
                            ],
                        }
                    ],
                    16,
                    expect=color,
                )
            fn = {
                "name": "get_temperature",
                "description": "Fetch the temperature in a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }
            msg = chat(
                "tool",
                "Use get_temperature for Paris. Call the tool now.",
                96,
                tools=[{"type": "function", "function": fn}],
                tool_choice="auto",
            )
            require(
                len(msg.get("tool_calls", [])) == 1
                and msg["tool_calls"][0]["function"]["name"] == "get_temperature"
                and json.loads(msg["tool_calls"][0]["function"]["arguments"])
                == {"city": "Paris"},
                "wrong function call",
            )
            chat(
                "sequence",
                "List all integers from 1 through 80 in ascending order, separated by commas. Output only the list.",
                128,
            )
            if not cached:
                chat(
                    "sparse",
                    "The secret key is APRICOT. "
                    + ("green sky " * 1090)
                    + "What was the secret key at the very beginning? Return only that word.",
                    16,
                    expect="apricot",
                )
            if long_prompt:
                # A distinct prompt forces a new prefill. Check actual input length.
                capture_memory("before_long_prompt")
                chat(
                    "long-prefill",
                    "Remember the word ORCHID at the start of this passage. "
                    + ("green sky " * 16384)
                    + "What word were you asked to remember? Reply with that word alone.",
                    16,
                    expect="orchid",
                )
                n = samples["long-prefill"]["usage"]["prompt_tokens"]
                require(32768 <= n < 33000, f"Unexpected prompt length {n}")
                details = (
                    samples["long-prefill"]["usage"].get("prompt_tokens_details") or {}
                )
                require(
                    (details.get("cached_tokens") or 0) < 48,
                    "Long-context test reused a nontrivial prefix",
                )
                capture_memory("after_long_prompt")
            if extra_prompt:
                # The 32K check remains mandatory. Measure one additional
                # request only with room for host activity. Never raise a guard.
                observation = {"outcome": "insufficient host headroom"}
                if pressure() == 1 and used() + 27 < cap:
                    capture_memory("before_extra_prompt")
                    try:
                        r = chat(
                            "extra-prefill",
                            "The word for this exercise is CEDAR. "
                            + ("blue sea " * 20480)
                            + "Which word was given at the beginning? Reply with that word alone.",
                            16,
                        )
                    except RuntimeError as e:
                        if len(e.args) != 2 or "Prefill would require" not in str(
                            e.args[1]
                        ):
                            raise
                        observation = {"outcome": "prefill guard", "detail": e.args[1]}
                    else:
                        usage = samples["extra-prefill"]["usage"]
                        n = usage["prompt_tokens"]
                        details = usage.get("prompt_tokens_details") or {}
                        require(40960 <= n < 41200, f"Unexpected extra length {n}")
                        require(
                            (details.get("cached_tokens") or 0) < 48,
                            "Extra test reused a nontrivial prefix",
                        )
                        correct = (r.get("content") or "").strip(
                            " \t\n."
                        ).upper() == "CEDAR"
                        observation = {
                            "outcome": "correct" if correct else "wrong answer",
                            "tokens": n,
                        }
                    capture_memory("after_extra_prompt")
                print("Exploratory 40K prefill", observation, flush=True)
                samples["extra-outcome"] = observation
            if cached:
                prefix = "This is a memory game. The original marker is LIME. " + (
                    "Read the words quietly. " * 90
                )
                chat(
                    "prefix", prefix + "Reply with the marker only.", 16, expect="lime"
                )
                time.sleep(2)
                chat(
                    "repeat",
                    prefix + "Reply with the marker only.",
                    16,
                    expect="lime",
                )
                chat(
                    "continued",
                    [
                        {
                            "role": "user",
                            "content": prefix + "Reply with the marker only.",
                        },
                        {"role": "assistant", "content": "LIME"},
                        {
                            "role": "user",
                            "content": "What was the marker? Reply in one word.",
                        },
                    ],
                    16,
                    expect="lime",
                )
                for key_name in ("repeat", "continued"):
                    hits = (
                        samples[key_name]["usage"]
                        .get("prompt_tokens_details", {})
                        .get("cached_tokens", 0)
                    )
                    print(key_name, "reported cached tokens", hits, flush=True)
                    require(hits > 0, f"No prefix cache hit for {key_name}")
                from concurrent.futures import ThreadPoolExecutor

                def pair(i):
                    marker = ["ORCHID", "SAPPHIRE"][i]
                    payload = {
                        "model": name,
                        "temperature": 0,
                        "max_tokens": 40,
                        "messages": [
                            {
                                "role": "user",
                                "content": f"Repeat only the word {marker} exactly ten times with spaces between the words.",
                            }
                        ],
                    }
                    resp = json.loads(ok("/v1/chat/completions", payload))
                    value = (
                        (resp["choices"][0]["message"].get("content") or "")
                        .strip()
                        .upper()
                    )
                    require(
                        value.split() == [marker] * 10,
                        "Unexpected concurrent reply " + value[:110],
                    )
                    return value

                with ThreadPoolExecutor(max_workers=2) as pool:
                    print(
                        "Parallel isolated requests",
                        list(pool.map(pair, [0, 1])),
                        flush=True,
                    )
            if bench:
                article = " ".join(
                    f"Line {i} contains a local reference to object {i * 3 + 1}."
                    for i in range(80)
                )
                numbers = (
                    article
                    + "\n\nContinue the sequence of even numbers, separated by commas, from 2 through 700. Provide the numbers only."
                )
                tasks = [
                    ("numbers", numbers, 0.0),
                    (
                        "code",
                        "Write a self-contained Python implementation of merge sort with type annotations, a clear docstring and five unit tests. Output the complete code only.",
                        0.0,
                    ),
                    (
                        "prose",
                        "Explain how to plan a community garden from scratch. Include a timeline for the first three seasons, tips for keeping volunteers engaged, and a funding plan. Use 500 words.",
                        1.0,
                    ),
                ]
                chat("warm", numbers, 40)
                for task, prompt, tempval in tasks:
                    for j in range(2):
                        chat(task + str(j), prompt, 128, temperature=tempval, seed=2603)
            abort = {
                "model": name,
                "temperature": 0,
                "max_tokens": 256,
                "stream": True,
                "messages": [
                    {
                        "role": "user",
                        "content": "Count from 0 to 1000 in order, one integer on each line.",
                    }
                ],
            }
            require(
                ok("/v1/chat/completions", abort, cancel=True) == "cancelled",
                "no stream to cancel",
            )
            time.sleep(1)
            chat(
                "after_cancel",
                "What is 12 multiplied by 9? Answer with the number only.",
                12,
                expect="108",
            )
            report = (profile / "logs" / "server.log").read_text()
            stats = [
                line.split(" - INFO - ")[-1]
                for line in report.splitlines()
                if "accept=" in line and "MTP[" in line
            ]
            print(
                "MTP records",
                len(stats),
                stats[-3:][0][:220] if stats else "",
                flush=True,
            )
            require(
                bool(stats) == mtp,
                "missing speculative cycles or unexpected speculation",
            )
            if mtp:
                require(
                    any(re.search(r"accept=[1-9]\d*/", line) for line in stats),
                    "no accepted draft tokens",
                )
            status, raw = request(base + "/unload", {})
            require(status in (200, 202), "Unexpected unload status " + str(status))
            print("Unload", status, json.loads(raw)["status"], flush=True)
            for _ in range(100):
                response = json.loads(ok("/v1/models/status"))
                entry = next(m for m in response["models"] if m["id"] == name)
                if not entry["loaded"] and used() < start + 6:
                    break
                time.sleep(0.5)
            else:
                raise RuntimeError("unload did not complete")
            observed.extend(
                row.split(" - INFO - ")[-1]
                for row in (profile / "logs" / "server.log").read_text().splitlines()
                if "Unloaded model: " in row
            )
            print(
                "Confirmed unloaded via model status, system usage",
                round(used(), 2),
                flush=True,
            )
        except Exception:
            print("Test failure. Last local server events:", flush=True)
            statuslog = profile / "logs" / "server.log"
            if statuslog.exists():
                for line in statuslog.read_text(errors="replace").splitlines()[-15:]:
                    if not re.search(
                        r"authorization|api.?key|secret|password",
                        line,
                        flags=re.IGNORECASE,
                    ):
                        print(line.replace(key, "[redacted]")[:260], flush=True)
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            finish.set()
            thread.join(3)
            print(
                "Temporary server stopped",
                proc.returncode,
                "peak",
                round(peak, 2),
                "end",
                round(used(), 2),
                "guard",
                guard,
                flush=True,
            )
            (profile / "settings.json").unlink(missing_ok=True)
            require(before == fingerprint(root), "model file sizes/timestamps changed")
            require(not guard, "memory guard triggered")
    if results:
        with results.open("x") as fp:
            json.dump(
                {
                    "mtp": mtp,
                    "depth": depth,
                    "peak_system_gib": round(peak, 2),
                    "load_seconds": load_seconds,
                    "before_system_gib": round(start, 2),
                    "loaded_system_gib": after_load,
                    "model_memory_records": observed,
                    "server_memory": server_memory,
                    "prefix_cache": cached,
                    "guard_ceiling_gib": 240,
                    "guard_preflight_gib": 228,
                    "samples": samples,
                    "cycles": stats,
                },
                fp,
                indent=2,
            )
    print("PASS", "draft" if mtp else "target", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--app", type=Path, required=True, help="verified combined app copy"
    )
    parser.add_argument(
        "--model", type=Path, required=True, help="verified Scampi model directory"
    )
    parser.add_argument(
        "--mtp", action="store_true", help="enable the real 2-bit draft"
    )
    parser.add_argument(
        "--depth", type=int, choices=range(1, 6), help="adaptive MTP ceiling"
    )
    parser.add_argument(
        "--results",
        type=Path,
        help="new local JSON file for the synthetic answers and timings",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--benchmark", action="store_true", help="add six warm 128-token timing trials"
    )
    group.add_argument(
        "--cache",
        action="store_true",
        help="exercise temporary prefix caching and concurrent requests",
    )
    parser.add_argument(
        "--long-prompt",
        action="store_true",
        help="also test a fresh roughly 32K prompt with the 240 GiB guard",
    )
    parser.add_argument(
        "--extra-prompt",
        action="store_true",
        help="record an optional fresh 40K recall attempt after the 32K check",
    )
    args = parser.parse_args()
    if args.extra_prompt and not args.long_prompt:
        parser.error("--extra-prompt requires --long-prompt")
    if args.depth and not args.mtp:
        parser.error("--depth requires --mtp")
    app = args.app.resolve(strict=True)
    model = args.model.resolve(strict=True)
    if args.results:
        dest = args.results.resolve()
        if (
            args.results.exists()
            or args.results.is_symlink()
            or model in dest.parents
            or app in dest.parents
        ):
            parser.error("Results need a new file outside the app and model")
    subprocess.run(
        ["/usr/bin/codesign", "--verify", "--strict", "--deep", str(app)], check=True
    )
    with tempfile.TemporaryDirectory(prefix="omlx-resident-") as temp:
        run(
            app,
            model,
            Path(temp).resolve(),
            args.mtp,
            args.benchmark,
            args.cache,
            args.depth,
            args.results,
            args.long_prompt,
            args.extra_prompt,
        )


if __name__ == "__main__":
    main()
