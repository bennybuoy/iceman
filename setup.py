"""PEP 517 setuptools build hook compiling ICEMAN pure ISO C99 native shared libraries.

Compiles the native C targets (``iceman_ice.c`` -> ``libiceman_ice.so``
and ``iceman_xic.c`` -> ``libiceman_xic.so``) into ``<build_lib>/iceman/_native/``
using portable ``-std=c99 -O3 -march=x86-64 -mtune=generic`` defaults (or ``-march=native``
when ``ICEMAN_NATIVE_OPT=1`` is set), with OpenMP support on Linux, macOS, and Windows.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py as _build_py

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:  # pragma: no cover
    try:
        from wheel.bdist_wheel import bdist_wheel as _bdist_wheel  # type: ignore[no-redef]
    except ImportError:
        _bdist_wheel = None  # type: ignore[assignment]


class BinaryDistribution(Distribution):
    """Mark distribution as platform-specific so wheels receive platform tags."""

    def has_ext_modules(self) -> bool:
        return True


def _shared_lib_filename(stem: str) -> str:
    if sys.platform == "darwin":
        return f"lib{stem}.dylib"
    if sys.platform == "win32":
        return f"{stem}.dll"
    return f"lib{stem}.so"


def _discover_c_targets(native_dir: Path) -> list[tuple[Path, str]]:
    if not native_dir.is_dir():
        return []
    targets: list[tuple[Path, str]] = []
    for src in sorted(native_dir.glob("iceman_*.c")):
        if src.name != "iceman_v4.c":
            targets.append((src, _shared_lib_filename(src.stem)))
    return targets


def _detect_darwin_libomp_prefix() -> Path | None:
    if os.environ.get("ICEMAN_NO_OPENMP", "").strip().lower() in ("1", "true", "yes"):
        return None
    env_prefix = os.environ.get("ICEMAN_LIBOMP_PREFIX", "").strip()
    candidates: list[Path] = []
    if env_prefix:
        candidates.append(Path(env_prefix))
    candidates.extend([
        Path("/opt/homebrew/opt/libomp"),
        Path("/usr/local/opt/libomp"),
        Path("/opt/local"),
    ])
    for cand in candidates:
        if (cand / "include" / "omp.h").is_file() and (
            (cand / "lib" / "libomp.dylib").is_file() or (cand / "lib" / "libomp.a").is_file()
        ):
            return cand
    return None


def _build_compile_command(src: Path, out_path: Path, native_dir: Path, install_name: str | None = None) -> list[str]:
    sources = [str(src)]
    if src.name == "iceman_ice.c":
        sources.append(str(native_dir / "iceman_v4.c"))
    machine = platform.machine().lower()
    is_x86_64 = machine in ("x86_64", "amd64")
    native_opt = os.environ.get("ICEMAN_NATIVE_OPT", "0").strip() == "1"
    extra_cflags = shlex.split(os.environ.get("CFLAGS", ""))

    if native_opt:
        opt_flags = ["-O3", "-march=native"]
    elif is_x86_64:
        opt_flags = ["-O3", "-march=x86-64", "-mtune=generic"]
    else:
        opt_flags = ["-O3"]

    default_cc = "clang" if sys.platform == "darwin" else "gcc"
    cc_cmd = shlex.split(os.environ.get("CC", default_cc), posix=(sys.platform != "win32")) or [default_cc]
    no_omp = os.environ.get("ICEMAN_NO_OPENMP", "").strip().lower() in ("1", "true", "yes")
    omp_flags_portable = ["-Wno-unknown-pragmas"] if no_omp else ["-fopenmp"]

    if sys.platform == "darwin":
        cc_name = os.path.basename(cc_cmd[0]).lower()
        omp_flags: list[str] = []
        if not no_omp and (cc_name == "gcc" or cc_name.startswith("gcc-")):
            omp_flags = ["-fopenmp"]
        else:
            omp_prefix = _detect_darwin_libomp_prefix()
            if omp_prefix is not None:
                omp_flags = [
                    "-Xpreprocessor", "-fopenmp",
                    f"-I{omp_prefix / 'include'}",
                    f"-L{omp_prefix / 'lib'}",
                    "-lomp",
                    f"-Wl,-rpath,{omp_prefix / 'lib'}",
                ]
            else:
                omp_flags = ["-Wno-unknown-pragmas"]
        return [
            *cc_cmd, *opt_flags, "-std=c99", "-fPIC", "-dynamiclib",
            f"-Wl,-install_name,@loader_path/{install_name or out_path.name}",
            f"-I{native_dir}", *omp_flags, *extra_cflags,
            *sources, "-lm", "-o", str(out_path),
        ]

    if sys.platform == "win32":
        win_link = ["-static-libgcc"] if no_omp else [
            "-static-libgcc", "-Wl,-Bstatic", "-lgomp", "-lpthread", "-Wl,-Bdynamic",
        ]
        return [
            *cc_cmd, *opt_flags, "-std=c99", "-shared", *omp_flags_portable,
            f"-I{native_dir}", *extra_cflags,
            *sources, *win_link, "-lm", "-o", str(out_path),
        ]

    return [
        *cc_cmd, *opt_flags, "-std=c99", "-fPIC", "-shared", *omp_flags_portable,
        f"-I{native_dir}", *extra_cflags,
        *sources, "-lm", "-o", str(out_path),
    ]


def _compile_one_target(src: Path, out_dir: Path, lib_filename: str, native_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / lib_filename
    tmp_path = out_dir / f".{lib_filename}.tmp.{os.getpid()}"
    cmd = _build_compile_command(src, tmp_path, native_dir, install_name=lib_filename)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to compile {src.name} -> {lib_filename} (exit {proc.returncode}).\n"
                f"Command: {' '.join(cmd)}\n"
                f"Stdout:\n{proc.stdout}\n"
                f"Stderr:\n{proc.stderr}"
            )
        os.replace(tmp_path, final_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return final_path


class BuildNativePy(_build_py):
    def get_source_files(self) -> list[str]:
        sources = list(super().get_source_files())
        for path in sorted(self._native_dir().glob("iceman_*")):
            if path.suffix in (".c", ".h"):
                sources.append(f"native/{path.name}")
        return sources

    def _native_dir(self) -> Path:
        return Path(__file__).resolve().parent / "native"

    def _native_output_dir(self) -> Path:
        return Path(self.build_lib) / "iceman" / "_native"

    def _skip_native(self) -> bool:
        return os.environ.get("ICEMAN_SKIP_NATIVE_BUILD", "").strip().lower() in ("1", "true", "yes")

    def _compile_native_libraries(self) -> list[Path]:
        if self._skip_native():
            return []
        native_dir = self._native_dir()
        targets = _discover_c_targets(native_dir)
        if not targets:
            raise RuntimeError(f"No native/iceman_*.c sources found in {native_dir}.")
        out_dir = self._native_output_dir()
        src_pkg_native = (Path(__file__).resolve().parent / "iceman" / "_native").resolve()
        if getattr(self, "editable_mode", False) or out_dir.resolve() == src_pkg_native:
            return []
        out_dir.mkdir(parents=True, exist_ok=True)
        for header in sorted(native_dir.glob("iceman_*_v41.h")):
            self.copy_file(str(header), str(out_dir / header.name))
        max_workers_env = os.environ.get("ICEMAN_BUILD_JOBS", "").strip()
        max_workers = min(len(targets), int(max_workers_env)) if (max_workers_env.isdigit() and int(max_workers_env) > 0) else min(len(targets), max(1, os.cpu_count() or 1))
        built: list[Path] = []
        if max_workers <= 1:
            for src, lib_name in targets:
                built.append(_compile_one_target(src, out_dir, lib_name, native_dir))
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = {pool.submit(_compile_one_target, src, out_dir, lib_name, native_dir): lib_name for src, lib_name in targets}
                for fut in as_completed(futs):
                    built.append(fut.result())
        return sorted(built)

    def run(self) -> None:
        super().run()
        self._built_native_libs = self._compile_native_libraries()
        if not getattr(self, "editable_mode", False):
            dest_core = Path(self.build_lib) / "iceman" / "_replay"
            self.mkpath(str(dest_core))
            for template in self._core_receipt_sources():
                self.copy_file(str(template), str(dest_core / template.name))
            dest_comp = Path(self.build_lib) / "iceman" / "_receipts_companion"
            self.mkpath(str(dest_comp))
            for path in self._receipt_sources():
                self.copy_file(str(path), str(dest_comp / path.name))

    def _core_receipt_sources(self):
        folder = self._native_dir().parent / "r" / "inst" / "receipts"
        return sorted(folder.glob("*.R"))

    def _receipt_sources(self):
        folder = self._native_dir().parent / "r" / "inst" / "receipts_companion"
        return sorted(folder.glob("*.R"))

    def get_outputs(self, include_bytecode: int = 1) -> list[str]:
        outputs = list(super().get_outputs(include_bytecode=include_bytecode))
        if not getattr(self, "editable_mode", False):
            dest_core = Path(self.build_lib) / "iceman" / "_replay"
            outputs.extend(str(dest_core / path.name) for path in self._core_receipt_sources())
            dest_comp = Path(self.build_lib) / "iceman" / "_receipts_companion"
            outputs.extend(str(dest_comp / path.name) for path in self._receipt_sources())
        if not self._skip_native():
            out_dir = self._native_output_dir()
            src_pkg_native = (Path(__file__).resolve().parent / "iceman" / "_native").resolve()
            if not getattr(self, "editable_mode", False) and out_dir.resolve() != src_pkg_native:
                for header in sorted(self._native_dir().glob("iceman_*_v41.h")):
                    cand = str(out_dir / header.name)
                    if cand not in outputs:
                        outputs.append(cand)
                for _, lib_name in _discover_c_targets(self._native_dir()):
                    cand = str(out_dir / lib_name)
                    if cand not in outputs:
                        outputs.append(cand)
        return outputs


cmdclass: dict[str, type] = {"build_py": BuildNativePy}

if _bdist_wheel is not None:
    class IcemanBdistWheel(_bdist_wheel):
        """Emit platform-tagged, Python-ABI-independent wheels for ctypes C-ABI libraries."""

        def finalize_options(self) -> None:
            super().finalize_options()
            self.root_is_pure = False

        def get_tag(self) -> tuple[str, str, str]:
            _, _, plat = super().get_tag()
            if sys.platform == "darwin" and plat.endswith("_universal2"):
                tokens = shlex.split(os.environ.get("CFLAGS", ""))
                archs = {tokens[i + 1] for i in range(len(tokens) - 1) if tokens[i] == "-arch"}
                if not ({"arm64", "x86_64"} <= archs):
                    arch = "arm64" if archs == {"arm64"} else ("x86_64" if archs == {"x86_64"} else platform.machine().lower())
                    if arch in ("arm64", "x86_64"):
                        plat = plat[: -len("_universal2")] + f"_{arch}"
            return ("py3", "none", plat)

    cmdclass["bdist_wheel"] = IcemanBdistWheel


if __name__ == "__main__":
    setup(
        distclass=BinaryDistribution,
        cmdclass=cmdclass,
    )
