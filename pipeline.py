from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Dict, Optional, Generator, Tuple
import subprocess
import time


@dataclass
class Stage:
    key: str
    name: str
    script: str
    args: List[str]
    category: str
    expected_outputs: List[str]


def default_stages() -> List[Stage]:
    return [
        Stage(
            key="semantic_extract",
            name="语义特征提取",
            script="Feature extractor/Semantic_feature_extraction.py",
            args=[],
            category="特征提取",
            expected_outputs=["*.npy"],
        ),
        Stage(
            key="detail_extract",
            name="细节特征提取",
            script="Feature extractor/detail_extracttion.py",
            args=[],
            category="特征提取",
            expected_outputs=["*.npy"],
        ),
        Stage(
            key="struct_extract",
            name="结构特征提取",
            script="Feature extractor/Structural_feature_extraction.py",
            args=[],
            category="特征提取",
            expected_outputs=["*.npy"],
        ),
        Stage(
            key="struct_select",
            name="结构特征筛选",
            script="Feature extractor/Structural_feature_selection.py",
            args=[],
            category="特征提取",
            expected_outputs=["*.npy"],
        ),
        Stage(
            key="semantic_decode",
            name="语义特征解码",
            script="Feature decoding/Semantic_feature_decoding.py",
            args=[],
            category="特征解码",
            expected_outputs=["*.pickle", "*.npy"],
        ),
        Stage(
            key="struct_decode",
            name="结构特征解码",
            script="Feature decoding/Structural_feature_decoding.py",
            args=[],
            category="特征解码",
            expected_outputs=["*.pickle", "*.npy"],
        ),
        Stage(
            key="detail_decode",
            name="细节特征解码",
            script="Feature decoding/detail_decoding.py",
            args=[],
            category="特征解码",
            expected_outputs=["*.pickle", "*.npy"],
        ),
        Stage(
            key="reconstruction",
            name="图像重建",
            script="Image reconstruction/Reconstruction.py",
            args=[],
            category="图像重建",
            expected_outputs=["*.png", "*.jpg"],
        ),
    ]


def build_command(python_exec: str, project_root: Path, stage: Stage, extra_args: Optional[List[str]] = None) -> List[str]:
    command = [python_exec, str(project_root / stage.script)]
    command.extend(stage.args)
    if extra_args:
        command.extend(extra_args)
    return command


def stream_process(command: List[str], cwd: Path) -> Generator[Tuple[str, str], None, int]:
    """Yield (kind, line). kind in {'stdout', 'stderr'} and return exit code."""
    process = subprocess.Popen(
        command,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    assert process.stdout is not None
    assert process.stderr is not None

    while True:
        stdout_line = process.stdout.readline()
        if stdout_line:
            yield "stdout", stdout_line.rstrip("\n")

        stderr_line = process.stderr.readline()
        if stderr_line:
            yield "stderr", stderr_line.rstrip("\n")

        if stdout_line == "" and stderr_line == "" and process.poll() is not None:
            break

        time.sleep(0.01)

    yield "exit", str(process.returncode)


def discover_artifacts(project_root: Path, patterns: Iterable[str], max_items: int = 50) -> List[Path]:
    result: List[Path] = []
    for pattern in patterns:
        result.extend(project_root.rglob(pattern))
    result = [p for p in result if p.is_file()]
    result.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return result[:max_items]


def pipeline_summary(stages: List[Stage]) -> Dict[str, List[Stage]]:
    groups: Dict[str, List[Stage]] = {}
    for s in stages:
        groups.setdefault(s.category, []).append(s)
    return groups
