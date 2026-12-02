"""Provision pinned comparison runtimes locally on macOS arm64."""

import argparse
import hashlib
import os
import platform
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEPS = HERE.parent / ".validation-deps"
TEMP = DEPS / "tmp"
JDK_HOME = DEPS / "jdk-21.0.9+10" / "Contents" / "Home"
R_VERSION = "1.0-9"
R_SHA256 = "5156acc4d63243bf95326d6285b0ba3cdf710697d67c233a12ae56f3d87ec708"
JDK_PACKAGE = "OpenJDK21U-jdk_aarch64_mac_hotspot_21.0.9_10.tar.gz"
JDK_URL = f"https://github.com/adoptium/temurin21-binaries/releases/download/jdk-21.0.9%2B10/{JDK_PACKAGE}"
JDK_SHA256 = "55a40abeb0e174fdc70f769b34b50b70c3967e0b12a643e6a3e23f9a582aac16"
MAVEN = "https://repo.maven.apache.org/maven2/org/apache/commons"
JARS = {
    "commons-statistics-distribution": (
        "1.3",
        "6bf7c94a18ef5b93bff5c9061de778176d92faffcbc59e0bdfe302ad011cd7f4",
    ),
    "commons-rng-client-api": (
        "1.6",
        "9b9cc84858789046b03636216aff2cf8062711a1d68478746e2a8cfc202be429",
    ),
    "commons-rng-sampling": (
        "1.6",
        "87c53aa15fd3a764a70d2253f417e0101af00679cb62c25d59a703a0f15675a8",
    ),
    "commons-numbers-core": (
        "1.3",
        "b0044350c733ed8604be101170edbae434950e3d2d21864ad228948a9daaaec8",
    ),
    "commons-numbers-combinatorics": (
        "1.3",
        "22485298bb05cae240460a5405848e0a6ba7883f95a1221144859346be0a0a1d",
    ),
    "commons-numbers-gamma": (
        "1.3",
        "62e24a9e6f446a157485ca926011550c01a0873832399a45a2ea6f9b223cba8d",
    ),
    "commons-numbers-rootfinder": (
        "1.3",
        "8ead6ce86e0ccfc56c71006d8d59d23513b93a65d5ef4cd86cb6a2385462afd4",
    ),
    "commons-numbers-fraction": (
        "1.3",
        "4be42795295b617a9ef74690e9ebff72ecdd03329e503496b4752f0179eba7c0",
    ),
}


def local_env():
    return {
        **os.environ,
        "TMPDIR": str(TEMP),
        "UV_CACHE_DIR": str(DEPS / "uv-cache"),
        "UV_PYTHON_DOWNLOADS": "never",
        "UV_CONCURRENT_DOWNLOADS": "1",
        "UV_CONCURRENT_INSTALLS": "1",
        "UV_CONCURRENT_BUILDS": "1",
        "R_LIBS_USER": str(DEPS / "R-library"),
        "R_ENVIRON_USER": str(TEMP / "empty-renviron"),
        "R_PROFILE_USER": str(TEMP / "empty-rprofile"),
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fetch(path, digest, *urls):
    if path.is_file() and sha256(path) == digest:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    errors = []
    for url in urls:
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "Gaussian-Window-Validation"}
            )
            with (
                urllib.request.urlopen(request, timeout=40) as response,
                partial.open("wb") as stream,
            ):
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
            if sha256(partial) != digest:
                raise ValueError(f"SHA-256 mismatch for {path.name}")
            partial.replace(path)
            return
        except (OSError, ValueError) as error:
            errors.append(str(error))
            partial.unlink(missing_ok=True)
    raise RuntimeError(f"Cannot fetch {path.name}: {'; '.join(errors)}")


def install_r(env):
    archive_name = f"truncnorm_{R_VERSION}.tar.gz"
    archive = TEMP / archive_name
    fetch(
        archive,
        R_SHA256,
        f"https://cloud.r-project.org/src/contrib/{archive_name}",
        f"https://cloud.r-project.org/src/contrib/Archive/truncnorm/{archive_name}",
    )
    library = DEPS / "R-library"
    library.mkdir(exist_ok=True)
    if not (library / "truncnorm" / "DESCRIPTION").is_file():
        subprocess.run(
            [
                "R",
                "CMD",
                "INSTALL",
                "--no-docs",
                "--no-help",
                "--no-demo",
                "-l",
                str(library),
                str(archive),
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            "Rscript",
            "--vanilla",
            "-e",
            'stopifnot(as.character(packageVersion("truncnorm")) == "1.0.9")',
        ],
        env=env,
        check=True,
    )


def install_torch(env):
    if (
        platform.system() != "Darwin"
        or platform.machine() != "arm64"
        or sys.version_info[:2] != (3, 13)
    ):
        raise RuntimeError("The checked native Torch lock targets macOS arm64 with CPython 3.13")
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            sys.executable,
            "--target",
            str(DEPS / "stable"),
            "--require-hashes",
            "--only-binary",
            ":all:",
            "-r",
            str(HERE / "requirements-native-macos-arm64.txt"),
        ],
        env=env,
        check=True,
    )


def install_apache(env):
    java = JDK_HOME / "bin" / "java"
    if not java.is_file():
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise RuntimeError("Bundled comparison setup targets macOS arm64")
        archive = TEMP / JDK_PACKAGE
        fetch(archive, JDK_SHA256, JDK_URL)
        with tarfile.open(archive, "r:gz") as source:
            source.extractall(DEPS, filter="data")
        archive.unlink()
    jar_path = DEPS / "jars"
    for name, (version, digest) in JARS.items():
        file = f"{name}-{version}.jar"
        fetch(jar_path / file, digest, f"{MAVEN}/{name}/{version}/{file}")
    classes = DEPS / "classes"
    classes.mkdir(exist_ok=True)
    subprocess.run(
        [
            str(java.with_name("javac")),
            "-cp",
            str(jar_path / "*"),
            "-d",
            str(classes),
            str(HERE / "CompareApache.java"),
        ],
        env=env,
        check=True,
    )
    subprocess.run([str(java), "-version"], env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("only", nargs="*", metavar="METHOD", help="subset of r, torch, apache")
    selected = parser.parse_args().only or ["r", "torch", "apache"]
    installers = {"r": install_r, "torch": install_torch, "apache": install_apache}
    if set(selected) - installers.keys():
        parser.error("comparison method must be r, torch, or apache")
    TEMP.mkdir(parents=True, exist_ok=True)
    env = local_env()
    for name in selected:
        print(f"Preparing {name} comparison", flush=True)
        installers[name](env)


if __name__ == "__main__":
    main()
