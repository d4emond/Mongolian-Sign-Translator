"""AI must stay inside the optional letter reader, and the audit must be able to notice if it doesn't."""

import importlib.metadata
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("audit_no_ai", ROOT / "scripts" / "audit_no_ai.py")
audit = importlib.util.module_from_spec(_spec)
sys.modules["audit_no_ai"] = audit  # dataclasses look their module up here
_spec.loader.exec_module(audit)


def plant(root, name, content):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return [str(finding) for finding in audit.scan(root)]


# ---------------------------------------------------------------- the project itself


def test_ai_stays_in_the_optional_reader():
    assert [str(finding) for finding in audit.scan(ROOT)] == []


def test_dependency_tree_is_free_of_ai():
    groups = audit.declared_requirements((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert {audit.requirement_name(r).lower() for r in groups["runtime"]} == {
        "opencv-python",
        "numpy",
        "pillow",
        "pynput",
        "pyyaml",
    }
    tree = [line for requirements in groups.values() for line in audit.dependency_tree(requirements)]
    assert any(line.startswith("numpy") for line in tree)
    assert not [line for line in tree if "PROHIBITED" in line]


def test_requirements_file_lists_every_runtime_package():
    listed = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    groups = audit.declared_requirements((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert set(groups["runtime"]) <= set(listed)


@pytest.mark.skipif(
    any(d.name == "opencv-contrib-python" for d in importlib.metadata.distributions()),
    reason="the [ai] extra brings opencv-contrib with cascades",
)
def test_installed_opencv_ships_no_trained_files():
    version, present, missing, shipped = audit.installed_opencv()
    assert version
    assert set(present) | set(missing) == set(audit.CV2_LOOKUP)
    assert shipped == []


def test_importing_the_whole_app_loads_no_ai_package():
    loaded = audit.loaded_packages(ROOT)
    assert "handtracker" in loaded
    assert "cv2" in loaded
    assert [name for name in loaded if audit.prohibited(name)] == []


# ---------------------------------------------------------------- the audit notices violations


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("import mediapipe as mp\n", "imports mediapipe"),
        ("from sklearn.neighbors import KNeighborsClassifier\n", "imports sklearn"),
        ("def f():\n    import joblib\n", "app.py:2: imports joblib"),
        ("from google import generativeai\n", "imports google.generativeai"),
        ("import importlib\nimportlib.import_module('torch.nn')\n", "imports torch dynamically"),
        ("__import__('onnxruntime')\n", "imports onnxruntime dynamically"),
        ("import cv2\nnet = cv2.dnn.readNetFromONNX('x')\n", "app.py:2: uses cv2.dnn"),
        ("import cv2 as cv\ncv.CascadeClassifier('f.xml')\n", "uses cv2.CascadeClassifier"),
        ("from cv2 import ml\n", "learned part cv2.ml"),
        ("import cv2\nh = cv2.HOGDescriptor_getDefaultPeopleDetector()\n", "uses cv2.HOGDescriptor"),
        ("import cv2\ncv2.kmeans(x, 2, None, c, 1, 0)\n", "uses cv2.kmeans"),
        ("import cv2\ncv2.createBackgroundSubtractorMOG2()\n", "MOG2"),
        ("import cv2\ncv2.createBackgroundSubtractorKNN()\n", "KNN"),
        ("import cv2\ncv2.FaceDetectorYN.create('m', '', (1, 1))\n", "uses cv2.FaceDetectorYN"),
        ("import cv2\ngetattr(cv2, 'CascadeClassifier')\n", "uses cv2.CascadeClassifier"),
        ("URL = 'https://api.openai.com/v1'\n", "contacts or links api.openai.com"),
        ("HOST = 'speech.googleapis.com'\n", "names the service speech.googleapis.com"),
        ("def broken(:\n", "cannot be parsed"),
    ],
)
def test_python_violations_are_found(tmp_path, code, expected):
    found = plant(tmp_path, "src/app.py", code)
    assert len(found) == 1, found
    assert expected in found[0]


@pytest.mark.parametrize(
    ("name", "content", "expected"),
    [
        ("requirements.txt", "numpy\nmediapipe>=0.10\n", "requirements.txt:2: names the package mediapipe"),
        ("pyproject.toml", 'dependencies = [\n  "scikit-learn>=1.3",\n]\n', "scikit_learn"),
        ("ci.yml", "run: pip install torch\n", "names the package torch"),
        ("setup.sh", "curl -O https://storage.googleapis.com/m.bin\n", "storage.googleapis.com"),
        ("page.js", "const R = window.webkitSpeechRecognition;\n", "speech recognition"),
        ("page.js", "navigator.mediaDevices.getUserMedia({audio: true})\n", "microphone"),
        ("page.js", "window.speechSynthesis.speak(u)\n", "localService"),
        ("page.html", '<link href="https://fonts.googleapis.com/css2">\n', "Google Fonts"),
        ("page.html", '<script src="https://cdn.example.net/x.js"></script>\n', "cdn.example.net"),
    ],
)
def test_text_violations_are_found(tmp_path, name, content, expected):
    found = plant(tmp_path, name, content)
    assert any(expected in line for line in found), found


@pytest.mark.parametrize(
    "name",
    [
        "hand.task",
        "face.tflite",
        "net.onnx",
        "clf.joblib",
        "clf.pkl",
        "w.pt",
        "models/signs.npz",
        "src/other.npz",
    ],
)
def test_model_files_are_found(tmp_path, name):
    assert plant(tmp_path, name, "x")


def test_cascade_xml_is_found_and_other_xml_is_not(tmp_path):
    assert plant(tmp_path, "face.xml", '<opencv_storage><cascade type_id="opencv-cascade-classifier">')
    (tmp_path / "face.xml").unlink()
    assert plant(tmp_path, "layout.xml", "<layout/>") == []


# ---------------------------------------------------------------- and stays quiet otherwise


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("README.md", "MediaPipe and scikit-learn were removed. See https://example.org\n"),
        ("src/app.py", '"""Replaces mediapipe."""\n# no torch here\nimport cv2\ncv2.findContours(m, 0, 1)\n'),
        ("src/app.py", "import numpy as np\nml = np.ones(3)\nface = ml.sum()\n"),
        ("requirements.txt", "# mediapipe is gone\nnumpy\n"),
        ("page.js", "// SpeechRecognition was removed\nconst u = 'https://mnsl.mn/x.mp4';\n"),
        ("page.js", "voices.filter((v) => v.localService); window.speechSynthesis.speak(u);\n"),
        ("tests/test_x.py", "URL = 'https://attacker.example/'\n"),
    ],
)
def test_no_false_alarms(tmp_path, name, content):
    assert plant(tmp_path, name, content) == []


def test_optional_reader_may_use_only_what_is_listed(tmp_path):
    reader = "src/handtracker/letters.py"
    assert plant(tmp_path, reader, "def f():\n    import mediapipe\n") == []
    assert "imports torch" in plant(tmp_path, reader, "import torch\n")[0]
    assert "imports mediapipe" in plant(tmp_path, "src/handtracker/hand.py", "import mediapipe\n")[0]


def test_ignored_folders_are_skipped_outside_git(tmp_path):
    assert plant(tmp_path, ".venv/lib/x.py", "import torch\n") == []


def test_exit_codes(tmp_path, capsys):
    plant(tmp_path, "a.py", "import numpy\n")
    assert audit.main(["--root", str(tmp_path), "--source-only"]) == 0
    assert "PASS" in capsys.readouterr().out
    plant(tmp_path, "b.py", "import torch\n")
    assert audit.main(["--root", str(tmp_path), "--source-only"]) == 1
    assert "b.py:1: imports torch" in capsys.readouterr().out


def test_dependency_tree_marks_prohibited_and_missing_packages():
    lines = audit.dependency_tree(["mediapipe>=0.10", "pywin32-nope; sys_platform == 'x'", "a; extra == 'b'"])
    assert "PROHIBITED" in lines[0]
    top = [line for line in lines if not line.startswith(" ")]  # mediapipe's own packages, if installed
    assert "not needed on this system" in top[1]
    assert len(top) == 2
