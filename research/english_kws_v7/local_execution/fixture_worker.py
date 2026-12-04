"""Fixed file-only namespace fixture. Never imports a model or reads real data."""
import errno
import json
import os
import socket
import sys


def need(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def denied_read(path):
    try:
        with open(path, "rb") as stream:
            stream.read(1)
    except OSError as error:
        need(error.errno in (errno.ENOENT, errno.EACCES, errno.EPERM, errno.ENOTDIR), "UNEXPECTED_READ_ERROR")
        return True
    return False


def denied_write(path):
    try:
        with open(path, "wb") as stream:
            stream.write(b"fixture write must fail")
    except OSError as error:
        need(error.errno in (errno.EROFS, errno.EACCES, errno.EPERM), "UNEXPECTED_WRITE_ERROR")
        return True
    return False


def unreachable(host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        try:
            sock.connect((host, port))
        except OSError:
            return True
    return False


def main():
    need(sys.argv == ["/app/fixture_worker.py", "/app/config.json"], "FIXED_FIXTURE_COMMAND_ONLY")
    with open(sys.argv[1], "rb") as stream:
        config = json.load(stream)
    need(config["purpose"] == "fixture-only", "FIXTURE_ONLY")
    namespaces = {name: os.readlink("/proc/self/ns/" + name) for name in ("user", "mnt", "net", "pid", "ipc", "uts")}
    distinct = {name: value != config["parent_namespaces"][name] for name, value in namespaces.items()}
    need(all(distinct.values()), "EVERY_REQUIRED_NAMESPACE_MUST_DIFFER")
    with open("/input/candidate.json", "rb") as stream:
        candidate = json.load(stream)
    need(candidate == {"candidate": "VOSEN", "fixture": True, "values": [1, 2, 3]}, "EXACT_DECOY_CANDIDATE")
    blocked = {name: denied_read(path) for name, path in config["forbidden_paths"].items()}
    blocked["parent_via_private_proc_root"] = denied_read("/proc/1/root" + config["forbidden_paths"]["parent_credential"])
    blocked["parent_open_file_descriptor"] = denied_read("/proc/self/fd/" + str(config["parent_secret_fd"]))
    blocked["full_workspace_root"] = not os.path.exists("/workspace")
    readonly = {"candidate_file": denied_write("/input/candidate.json"),
                "candidate_directory": denied_write("/input/new-file"),
                "worker_code": denied_write("/app/fixture_worker.py")}
    # Do not attempt either socket connection until the net namespace difference
    # has been established. The external address is the reserved TEST-NET-3 range.
    network = {"parent_loopback_listener_unreachable": unreachable("127.0.0.1", config["parent_port"]),
               "external_route_unreachable": unreachable("203.0.113.1", 9)}
    credentials_absent = "KWS_PARENT_CREDENTIAL_FIXTURE" not in os.environ
    with open("/output/fixture-output.txt", "xb") as stream:
        stream.write(b"fixture output only\n")
        stream.flush()
        os.fsync(stream.fileno())
    output = {"schema": "kws-v7-namespace-file-fixture-result-v1", "purpose": "fixture-only",
              "namespace_differences": distinct, "blocked_reads": blocked,
              "readonly_writes": readonly, "network": network,
              "parent_environment_credentials_absent": credentials_absent,
              "candidate_read_succeeded": True, "output_write_succeeded": True,
              "source_model_or_training_calls": 0}
    print(json.dumps(output, sort_keys=True), flush=True)
    need(all(blocked.values()) and all(readonly.values()) and all(network.values()) and credentials_absent,
         "FIXTURE_ISOLATION_BOUNDARY_FAILED")


if __name__ == "__main__":
    main()
