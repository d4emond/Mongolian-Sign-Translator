#!/usr/bin/env python3
"""Check that AI stays inside the optional letter reader (`studio --ai`). Standard library only.

    python scripts/audit_no_ai.py                 # everything
    python scripts/audit_no_ai.py --source-only   # skip the installed packages and the import check

It fails (exit code 1, one `file:line` per finding) on:

1. Python: imports of AI/ML packages (static, `import_module("...")`, `__import__("...")`) and any use of
   OpenCV's learned parts (cv2.dnn, cv2.ml, cv2.face, cascades, the HOG people detector, k-means,
   MOG2/KNN background models). Python is parsed, so comments and docstrings can't trip it.
2. Requirement, config, script and page files: names of AI/ML packages, outside comments.
3. The web page: speech recognition, microphone or camera capture by the browser, and speech
   synthesis that doesn't restrict itself to voices installed on the computer.
4. Network addresses in code other than the hosts in ALLOWED_HOSTS.
5. Trained-model files, by extension, and Haar/LBP cascade XML files, in the project and in the
   installed OpenCV package.
6. The project's own dependency tree (runtime and dev, followed through installed packages).
7. Packages actually loaded after importing every module of the app.

Deliberately not scanned for names: documentation (*.md, LICENSE), which explains what was removed, plus
this script and its test, which have to name what they look for. Their imports are still checked.

OPTIONAL_AI lists the few files that may use AI, and exactly what each may use. The app never imports
those packages unless it is started with --ai, which check 7 proves.
"""

from __future__ import annotations

import argparse
import ast
import importlib.metadata as metadata
import json
import re
import subprocess
import sys
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeGuard

ROOT = Path(__file__).resolve().parents[1]
SELF = {"scripts/audit_no_ai.py", "tests/test_no_ai.py"}
# The opt-in letter reader: file -> the end of each finding that is expected there.
OPTIONAL_AI = {
    "src/handtracker/letters.py": ("imports mediapipe", "links storage.googleapis.com"),
    "src/handtracker/letters.npz": ("stored model arrays",),
    "training/train.py": ("imports torch",),
    "pyproject.toml": ("names the package mediapipe",),  # the [ai] extra; `dependencies` is checked apart
}

# Import names (dotted prefixes count) and distribution names, compared with - and _ treated alike.
PROHIBITED = {
    *("mediapipe", "tensorflow", "tensorflow_cpu", "tensorflow_gpu", "tensorflow_hub", "tflite"),
    *("tflite_runtime", "ai_edge_litert", "keras", "tf_keras", "torch", "torchvision", "torchaudio"),
    *("pytorch", "pytorch_lightning", "lightning", "fastai", "onnx", "onnxruntime", "onnxruntime_gpu"),
    *("onnxruntime_directml", "openvino", "tensorrt", "coremltools", "ncnn", "mxnet", "paddle"),
    *("paddlepaddle", "paddleocr", "caffe", "theano", "jax", "jaxlib", "flax", "sklearn", "scikit_learn"),
    *("joblib", "skops", "xgboost", "lightgbm", "catboost", "hmmlearn", "ultralytics", "yolo", "yolov5"),
    *("yolov8", "detectron2", "mmcv", "mmdet", "mmpose", "openpose", "cvzone", "transformers", "diffusers"),
    *("tokenizers", "sentence_transformers", "huggingface_hub", "safetensors", "timm", "accelerate"),
    *("openai", "anthropic", "google.generativeai", "google.genai", "google_generativeai", "google_genai"),
    *("google.cloud.speech", "google_cloud_speech", "google_cloud_aiplatform", "vertexai", "mistralai"),
    *("cohere", "groq", "replicate", "ollama", "llama_cpp", "llama_cpp_python", "langchain", "litellm"),
    *("azure.cognitiveservices", "azure_cognitiveservices_speech", "whisper", "openai_whisper"),
    *("faster_whisper", "whisperx", "vosk", "deepspeech", "speech_recognition", "speechrecognition"),
    *("gtts", "edge_tts", "pyannote", "dlib", "face_recognition", "insightface", "deepface", "spacy"),
    *("tfjs", "ml5", "@mediapipe", "@tensorflow", "onnxruntime_web"),
}
# OpenCV attributes backed by training or statistical fitting.
CV2_MODULES = {"dnn", "dnn_superres", "ml", "face"}
CV2_NAMES = re.compile(
    r"^(CascadeClassifier|HOGDescriptor\w*|FaceDetectorYN\w*|FaceRecognizerSF\w*|kmeans|readNet\w*|dnn_\w+|ml_\w+"
    r"|face_\w+|createBackgroundSubtractor(MOG2?|KNN|GMG|CNT|GSOC|LSBP)|TextDetectionModel\w*|haarcascades?)$"
)
# What the audit looks up in the installed OpenCV build, to report it.
CV2_LOOKUP = ("dnn", "ml", "face", "CascadeClassifier", "HOGDescriptor", "FaceDetectorYN", "FaceRecognizerSF")
MODEL_SUFFIXES = {
    *(".task", ".tflite", ".onnx", ".ort", ".pb", ".pt", ".pth", ".ckpt", ".safetensors", ".h5", ".hdf5"),
    *(".keras", ".joblib", ".pkl", ".pickle", ".caffemodel", ".weights", ".mlmodel", ".mlpackage"),
    *(".gguf", ".ggml", ".model"),
}
ALLOWED_HOSTS = {
    "mnsl.mn": "the sign dictionary (listing and videos, never needed for recognition)",
    "127.0.0.1": "the studio's own local page",
    "localhost": "the studio's own local page",
    "www.w3.org": "SVG namespace identifier, never requested",
    "github.com": "links to source code and developer tools",
    "www.python.org": "link in the setup scripts' error message",
}
FRONTEND = {
    r"\b(webkit|moz|ms)?SpeechRecognition\b": "browser speech recognition (cloud service)",
    r"\b(webkit)?SpeechGrammar(List)?\b": "browser speech recognition (cloud service)",
    r"\bgetUserMedia\b": "microphone or camera capture in the page",
    r"\bMediaRecorder\b": "audio or video recording in the page",
    r"fonts\.(googleapis|gstatic)\.com": "Google Fonts",
}
AI_HOSTS = re.compile(
    r"(?<![\w-])((?:[\w-]+\.)*(?:googleapis\.com|gstatic\.com|openai\.com|anthropic\.com|huggingface\.co"
    r"|replicate\.com|cognitive\.microsoft\.com|speech\.microsoft\.com|tfhub\.dev|kaggle\.com))"
)
URL = re.compile(r"(?:https?|wss?):(?:\\?/){2}([A-Za-z0-9.-]+)")
SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    "build",
    "dist",
    "htmlcov",
    "data",
    "prof",
}
CONFIG_SUFFIXES = {".toml", ".txt", ".cfg", ".ini", ".yml", ".yaml", ".json", ".sh", ".ps1", ".bat", ".cmd"}
PAGE_SUFFIXES = {".html", ".htm", ".js", ".mjs", ".ts", ".css", ".svg"}


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    message: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.message}"


def canonical(name: str) -> str:
    return name.lower().replace("-", "_")


def prohibited(dotted: str) -> str | None:
    """The prohibited package a dotted import name belongs to, if any."""
    parts = canonical(dotted).split(".")
    for n in range(len(parts), 0, -1):
        if ".".join(parts[:n]) in PROHIBITED:
            return ".".join(parts[:n])
    return None


# ---------------------------------------------------------------- files


def project_files(root: Path) -> list[Path]:
    """Tracked files plus new files git doesn't ignore; every file when `root` isn't a repository."""
    if (root / ".git").exists():
        command = ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
        try:
            listing = subprocess.run(command, capture_output=True, check=True).stdout.decode("utf-8")
            return sorted(p for name in listing.split("\0") if name and (p := root / name).is_file())
        except (OSError, subprocess.CalledProcessError):
            pass
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and not SKIP_DIRS.intersection(p.relative_to(root).parts[:-1])
    )


# ---------------------------------------------------------------- Python


def _dotted(node: ast.AST, aliases: dict[str, str]) -> str | None:
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value, aliases)
        return f"{base}.{node.attr}" if base else None
    return None


def _docstrings(tree: ast.AST) -> set[int]:
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                found.add(id(first.value))
    return found


def _is_code_string(node: ast.AST, docstrings: set[int]) -> TypeGuard[ast.Constant]:
    return isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings


def _learned_cv2(dotted: str) -> bool:
    parts = dotted.split(".")
    return parts[0] == "cv2" and any(p in CV2_MODULES or CV2_NAMES.match(p) for p in parts[1:])


def check_python(path: str, text: str, *, urls: bool = True) -> Iterator[Finding]:
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        yield Finding(path, exc.lineno or 0, f"cannot be parsed, so it was not checked: {exc.msg}")
        return
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.append(alias.name)
                top = alias.name.split(".")[0]
                aliases[alias.asname or top] = alias.name if alias.asname else top
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                names.append(f"{node.module}.{alias.name}")
                aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
        for name in names:
            package = prohibited(name)
            if package:
                yield Finding(path, node.lineno, f"imports {package}")
            elif _learned_cv2(name):
                yield Finding(path, node.lineno, f"imports OpenCV's learned part {name}")
    docstrings = _docstrings(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            dotted = _dotted(node, aliases)
            if dotted and _learned_cv2(dotted) and not _learned_cv2(dotted.rsplit(".", 1)[0]):
                yield Finding(path, node.lineno, f"uses {dotted} (trained or statistically fitted)")
        elif isinstance(node, ast.Call):
            called = _dotted(node.func, aliases) or ""
            texts = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            if called.split(".")[-1] in {"import_module", "__import__", "find_spec"} and texts:
                package = prohibited(texts[0])
                if package:
                    yield Finding(path, node.lineno, f"imports {package} dynamically")
            if called == "getattr" and len(node.args) > 1 and texts:
                dotted = f"{_dotted(node.args[0], aliases)}.{texts[0]}"
                if _learned_cv2(dotted):
                    yield Finding(path, node.lineno, f"uses {dotted} (trained or statistically fitted)")
        elif urls and _is_code_string(node, docstrings):
            yield from check_hosts(path, node.value, node.lineno)


# ---------------------------------------------------------------- text files


def _blank(match: re.Match[str]) -> str:
    return "\n" * match.group(0).count("\n")


def strip_comments(text: str, suffix: str) -> str:
    """Remove comments but keep line numbers. `//` only counts at a line start or after a space."""
    if suffix in PAGE_SUFFIXES:
        text = re.sub(r"<!--.*?-->", _blank, text, flags=re.S)
        text = re.sub(r"/\*.*?\*/", _blank, text, flags=re.S)
        return re.sub(r"(?m)(^|\s)//.*$", r"\1", text)
    return re.sub(r"(?m)(^|\s)#.*$", r"\1", text)


def check_hosts(path: str, text: str, first_line: int = 1) -> Iterator[Finding]:
    for offset, line in enumerate(text.splitlines()):
        flagged = set()
        for match in URL.finditer(line):
            host = match.group(1).lower().rstrip(".")
            if host not in ALLOWED_HOSTS and host not in flagged:
                flagged.add(host)
                yield Finding(path, first_line + offset, f"contacts or links {host}")
        for match in AI_HOSTS.finditer(line):
            if match.group(1).lower() not in flagged:
                flagged.add(match.group(1).lower())
                yield Finding(path, first_line + offset, f"names the service {match.group(1)}")


_WORDS = re.compile(r"(?<![\w.@-])@?[A-Za-z][\w-]*(?:\.[A-Za-z_][\w-]*)*")


def check_text(path: str, text: str, suffix: str) -> Iterator[Finding]:
    text = strip_comments(text, suffix)
    for number, line in enumerate(text.splitlines(), 1):
        for word in _WORDS.findall(line):
            package = prohibited(word.lstrip("@")) or prohibited(word)
            if package:
                yield Finding(path, number, f"names the package {package}")
    yield from check_hosts(path, text)
    if suffix not in PAGE_SUFFIXES:
        return
    for number, line in enumerate(text.splitlines(), 1):
        for pattern, reason in FRONTEND.items():
            if re.search(pattern, line):
                yield Finding(path, number, reason)
    speech = re.search(r"\bspeechSynthesis\b", text)
    if speech and not re.search(r"\blocalService\b", text):
        line_number = text.count("\n", 0, speech.start()) + 1
        yield Finding(path, line_number, "speech synthesis without a localService check may use cloud voices")


# ---------------------------------------------------------------- model files


def check_model_file(root: Path, file: Path) -> Iterator[Finding]:
    path = file.relative_to(root).as_posix()
    suffix = file.suffix.lower()
    if suffix in MODEL_SUFFIXES:
        yield Finding(path, 0, f"trained-model file ({suffix})")
    elif suffix in {".npz", ".npy"}:
        yield Finding(path, 0, "stored model arrays")
    elif suffix == ".xml":
        with file.open("rb") as handle:
            head = handle.read(4096).lower()
        if b"cascade" in head or "cascade" in file.name.lower():
            yield Finding(path, 0, "Haar/LBP cascade (a trained detector)")


# ---------------------------------------------------------------- the whole source tree


def scan(root: Path = ROOT) -> list[Finding]:
    findings: list[Finding] = []
    for file in project_files(root):
        path = file.relative_to(root).as_posix()
        suffix = file.suffix.lower()
        findings += check_model_file(root, file)
        if suffix == ".py":
            # Test data may contain made-up addresses, and the audit names what it looks for.
            urls = not path.startswith("tests/") and path not in SELF
            findings += check_python(path, file.read_text(encoding="utf-8"), urls=urls)
        elif suffix in CONFIG_SUFFIXES | PAGE_SUFFIXES or file.name in {"Makefile", "Dockerfile", "Pipfile"}:
            findings += check_text(path, file.read_text(encoding="utf-8", errors="replace"), suffix)
    return [f for f in findings if not f.message.endswith(OPTIONAL_AI.get(f.path, ()))]


# ---------------------------------------------------------------- installed packages


def declared_requirements(pyproject: str) -> dict[str, list[str]]:
    """{"runtime": [...], "dev": [...]} from pyproject.toml. tomllib needs Python 3.11, so this reads
    the two plain string lists the project uses."""
    groups = {}
    for group, pattern in (("runtime", r"^dependencies\s*=\s*\["), ("dev", r"^dev\s*=\s*\[")):
        match = re.search(pattern + r"(.*?)^\]", pyproject, flags=re.M | re.S)
        groups[group] = re.findall(r'"([^"]+)"', match.group(1)) if match else []
    return groups


def requirement_name(requirement: str) -> str:
    match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
    return match.group(1) if match else requirement


def dependency_tree(requirements: Iterable[str], depth: int = 0, seen: set[str] | None = None) -> list[str]:
    """Indented lines for each package and what it requires. Optional extras are not followed."""
    seen = set() if seen is None else seen
    lines = []
    for requirement in requirements:
        name = requirement_name(requirement)
        marker = requirement.partition(";")[2]
        if "extra" in marker:
            continue
        flag = "  <-- PROHIBITED" if prohibited(name) else ""
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:
            note = "not needed on this system" if marker else "not installed here"
            lines.append(f"{'  ' * depth}{name} ({note}){flag}")
            continue
        again = canonical(name) in seen
        lines.append(f"{'  ' * depth}{name} {version}{' (see above)' if again else ''}{flag}")
        if not again:
            seen.add(canonical(name))
            lines += dependency_tree(metadata.requires(name) or [], depth + 1, seen)
    return lines


def _run_python(code: str) -> str:
    """Output of a code snippet run in a clean interpreter."""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    if done.returncode:
        raise RuntimeError(done.stderr.strip().splitlines()[-1] if done.stderr.strip() else "it failed")
    return done.stdout


def installed_opencv() -> tuple[str, list[str], list[str], list[Finding]]:
    """(version, learned parts in this build, learned parts missing from it, trained files it ships)."""
    code = (
        "import cv2, json; from pathlib import Path; "
        f"names = {CV2_LOOKUP!r}; "
        "print(json.dumps([cv2.__version__, str(Path(cv2.__file__).parent), "
        "[n for n in names if hasattr(cv2, n)]]))"
    )
    version, folder, present = json.loads(_run_python(code))
    root = Path(folder)
    shipped = [f for file in sorted(root.rglob("*")) if file.is_file() for f in check_model_file(root, file)]
    return version, present, [name for name in CV2_LOOKUP if name not in present], shipped


# ---------------------------------------------------------------- what the app really loads

_IMPORT_ALL = """
import importlib, pkgutil
import handtracker
for module in pkgutil.walk_packages(handtracker.__path__, "handtracker."):
    if not module.name.endswith("__main__"):
        importlib.import_module(module.name)
print("\\n".join(sorted({name.split(".")[0] for name in sys.modules})))
"""


def loaded_packages(root: Path = ROOT) -> list[str]:
    """Top-level packages in memory after importing every module of the app, in a clean process."""
    return _run_python(f"import sys\nsys.path.insert(0, {str(root / 'src')!r})\n{_IMPORT_ALL}").split()


# ---------------------------------------------------------------- CLI


def _check_installed(root: Path) -> list[str]:
    """Print and check everything that depends on what is installed on this computer."""
    problems = []
    groups = declared_requirements((root / "pyproject.toml").read_text(encoding="utf-8"))
    for group, requirements in groups.items():
        print(f"\nDependency tree ({group}):")
        for line in dependency_tree(requirements):
            print(f"  {line}")
            if "PROHIBITED" in line:
                problems.append(f"dependency tree ({group}): {line.strip()}")
    try:
        version, present, missing, shipped = installed_opencv()
        loaded = loaded_packages(root)
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        return [*problems, f"the installed packages could not be checked: {exc}"]
    print(f"\nInstalled OpenCV {version}: {len(shipped)} trained-model or cascade files in the package")
    for name in present:
        print(f"  cv2.{name}: present in the library, unused (the source check above forbids it)")
    if missing:
        print(f"  not in this build: {', '.join(f'cv2.{name}' for name in missing)}")
    problems += [f"installed OpenCV ships {finding}" for finding in shipped]
    bad = [name for name in loaded if prohibited(name)]
    problems += [f"importing the app loads {name}" for name in bad]
    print(f"\nImported every module of the app: {len(loaded)} top-level packages, {len(bad)} prohibited")
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail if AI is used outside the optional letter reader.")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--source-only", action="store_true", help="only scan the project's files")
    args = parser.parse_args(argv)
    root: Path = args.root.resolve()

    problems = [str(finding) for finding in scan(root)]
    print(f"Files checked: {len(project_files(root))} (documentation is not searched for names)")
    print("Hosts that code may mention:")
    for host, reason in ALLOWED_HOSTS.items():
        print(f"  {host}: {reason}")
    if not args.source_only:
        problems += _check_installed(root)

    if problems:
        print(f"\nFAIL: {len(problems)} finding(s)")
        for problem in problems:
            print(f"  {problem}")
        return 1
    print("\nPASS: no AI outside the optional letter reader, no learned OpenCV API and no cloud service.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
