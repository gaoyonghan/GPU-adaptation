"""Restore the A100 environments and open a Bash session in one of them."""

import argparse
import errno
import os
import re
import shlex
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

ENVIRONMENTS = ("venv", "venv_tf")
INSTALL_DIR = Path("/opt/segmentation-env")
BASE_PYTHON = Path("/usr/bin/python3.10")
SITE_PACKAGES = Path("lib/python3.10/site-packages")


def environments_ready(install_dir: Path) -> bool:
    return all(
        (install_dir / name / "pyvenv.cfg").is_file()
        and (install_dir / name / SITE_PACKAGES).is_dir()
        and (install_dir / name / "bin/activate").is_file()
        and os.access(install_dir / name / "bin/python", os.X_OK)
        for name in ENVIRONMENTS
    )


def install_environments(archive: Path, install_dir: Path, base_python: Path) -> None:
    if environments_ready(install_dir):
        return
    if install_dir.exists() or install_dir.is_symlink():
        raise RuntimeError(f"现有环境不完整，请先检查或移开 {install_dir}")
    if not archive.is_file():
        raise FileNotFoundError(f"找不到环境压缩包 {archive}")
    if not os.access(base_python, os.X_OK):
        raise RuntimeError(f"找不到可执行的 Python 3.10 {base_python}")

    print(f"正在解压 {archive.name} 到 {install_dir}", flush=True)
    # Prepare both environments on the same filesystem before publishing them.
    with TemporaryDirectory(prefix=".segmentation-env-", dir=install_dir.parent) as temp:
        restored = Path(temp) / install_dir.name
        restored.mkdir()
        subprocess.run(
            [
                "tar", "-xzf", str(archive), "--no-same-owner",
                "-C", str(restored), "--", *ENVIRONMENTS,
            ],
            check=True,
        )
        for name in ENVIRONMENTS:
            bin_dir = restored / name / "bin"
            activate = bin_dir / "activate"
            env_path = shlex.quote(str(install_dir / name))
            content, count = re.subn(
                r"^VIRTUAL_ENV=.*$",
                lambda _: f"VIRTUAL_ENV={env_path}",
                activate.read_text(encoding="utf-8"),
                count=1,
                flags=re.MULTILINE,
            )
            if count != 1:
                raise RuntimeError(f"无法更新 {name}/bin/activate 中的 VIRTUAL_ENV")
            activate.write_text(content, encoding="utf-8")
            for filename in ("python", "python3", "python3.10"):
                interpreter = bin_dir / filename
                interpreter.unlink(missing_ok=True)
                interpreter.symlink_to(base_python)

        if not environments_ready(restored):
            raise RuntimeError("压缩包缺少环境配置或依赖目录")
        try:
            restored.rename(install_dir)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not environments_ready(
                install_dir
            ):
                raise


def launch_shell(env_dir: Path) -> None:
    packages = env_dir / SITE_PACKAGES
    libraries = sorted(path for path in (packages / "nvidia").glob("*/lib") if path.is_dir())
    torch_lib = packages / "torch/lib"
    if torch_lib.is_dir():
        libraries.append(torch_lib)
    shell_env = dict(os.environ)
    shell_env["LD_LIBRARY_PATH"] = os.pathsep.join(map(str, libraries))
    shell_env.setdefault("PYDANTIC_DISABLE_PLUGINS", "__all__")
    bash = "/bin/bash"
    os.execve(
        bash,
        [bash, "--noprofile", "--rcfile", str(env_dir / "bin/activate"), "-i"],
        shell_env,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="解压并启动 A100 项目的虚拟环境")
    parser.add_argument("environment", nargs="?", choices=ENVIRONMENTS, default="venv")
    args = parser.parse_args()
    archive = Path(__file__).resolve().with_name("segmentation-venvs.tar.gz")
    try:
        install_environments(archive, INSTALL_DIR, BASE_PYTHON)
        launch_shell(INSTALL_DIR / args.environment)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"环境启动失败：{error}\n")


if __name__ == "__main__":
    main()
