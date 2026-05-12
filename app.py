from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict
from datetime import datetime
import traceback
import shlex
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from pipeline import (
    default_stages,
    build_command,
    stream_process,
    discover_artifacts,
    pipeline_summary,
)


st.set_page_config(page_title="MindDiffuser 可视化系统", page_icon="🧠", layout="wide")

st.markdown(
    """
    <style>
    .main-title {font-size: 2.1rem; font-weight: 800; margin-bottom: 0.2rem;}
    .sub-title {color: #6b7280; margin-bottom: 1.2rem;}
    .card {padding: 0.9rem 1rem; border: 1px solid #e5e7eb; border-radius: 14px; background: #fafafa;}
    .small {color: #6b7280; font-size: 0.85rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("<div class='main-title'>MindDiffuser 全流程可视化系统</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>流程执行与结果展示平台</div>", unsafe_allow_html=True)

current_dir = Path(__file__).resolve().parent
project_root_default = current_dir.parent.resolve()
default_achievement_dir = (current_dir / "成果图").resolve()
default_achievement_dir.mkdir(parents=True, exist_ok=True)

if "run_history" not in st.session_state:
    st.session_state.run_history = []
if "stage_status" not in st.session_state:
    st.session_state.stage_status = {}
if "last_run_time" not in st.session_state:
    st.session_state.last_run_time = None
if "stage_elapsed" not in st.session_state:
    st.session_state.stage_elapsed = {}
if "imported_dataset" not in st.session_state:
    st.session_state.imported_dataset = None


def init_stage_status(stages):
    if not st.session_state.stage_status:
        st.session_state.stage_status = {s.key: "idle" for s in stages}


def status_cn(status: str) -> str:
    return {
        "idle": "未运行",
        "running": "运行中",
        "success": "成功",
        "failed": "失败",
        "skipped": "跳过",
    }.get(status, status)


def estimate_stage_outputs(project_root: Path, stages) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for s in stages:
        files = discover_artifacts(project_root, s.expected_outputs, max_items=5000)
        counts[s.key] = len(files)
    return counts


def render_flow_graph_with_outputs(stages, output_counts: Dict[str, int]):
    category_color = {
        "特征提取": "#3b82f6",
        "特征解码": "#10b981",
        "图像重建": "#f59e0b",
    }
    lines = [
        "digraph G {",
        "rankdir=LR;",
        "graph [splines=true, overlap=false, nodesep=0.4, ranksep=0.6];",
        "node [fontname=Helvetica, penwidth=1.8];",
    ]

    for i, s in enumerate(stages):
        state = st.session_state.stage_status.get(s.key, "idle")
        border = "#ef4444" if state == "failed" else ("#22c55e" if state == "success" else ("#2563eb" if state == "running" else "#6b7280"))
        fill = category_color.get(s.category, "#9ca3af") + "22"
        elapsed = st.session_state.stage_elapsed.get(s.key)
        elapsed_text = f"\\n{elapsed:.1f}s" if isinstance(elapsed, float) else ""

        lines.append(
            f's{i} [shape=box, style="filled,rounded", label="{s.name}\\n[{s.category}]\\n{status_cn(state)}{elapsed_text}", color="{border}", fillcolor="{fill}"];'
        )

        out_label = f"产出: {','.join(s.expected_outputs)}\\n当前匹配文件: {output_counts.get(s.key, 0)}"
        lines.append(
            f'o{i} [shape=note, style="filled", label="{out_label}", color="#64748b", fillcolor="#f8fafc"];'
        )
        lines.append(f"s{i} -> o{i} [color=#94a3b8, style=dashed];")

        if i > 0:
            lines.append(f"s{i-1} -> s{i};")

    lines.append("}")
    st.graphviz_chart("\n".join(lines), use_container_width=True)


def classify_artifacts(paths: List[Path]) -> Dict[str, List[Path]]:
    groups = defaultdict(list)
    for p in paths:
        ext = p.suffix.lower()
        if ext in {".npy", ".npz", ".csv"}:
            groups["数组/表格数据"].append(p)
        elif ext in {".pt", ".pth", ".ckpt", ".pickle", ".pkl"}:
            groups["模型与权重"].append(p)
        elif ext in {".json", ".yaml", ".yml", ".txt", ".log"}:
            groups["日志与配置"].append(p)
        else:
            groups["其他文件"].append(p)
    return dict(groups)


def stage_status_badges(stages):
    cols = st.columns(len(stages))
    for i, s in enumerate(stages):
        status = st.session_state.stage_status.get(s.key, "idle")
        color = {
            "idle": "#9ca3af",
            "running": "#2563eb",
            "success": "#22c55e",
            "failed": "#ef4444",
            "skipped": "#f59e0b",
        }.get(status, "#9ca3af")
        cols[i].markdown(
            f"<div class='card'><b>{s.name}</b><br><span style='color:{color};font-weight:700'>{status_cn(status)}</span></div>",
            unsafe_allow_html=True,
        )


def inspect_array_file(file_path: Path) -> Dict[str, str]:
    arr = np.load(file_path, allow_pickle=True)
    if isinstance(arr, np.lib.npyio.NpzFile):
        keys = list(arr.keys())
        return {
            "文件类型": "npz",
            "键数量": str(len(keys)),
            "键列表": ", ".join(keys[:10]),
        }

    info: Dict[str, str] = {
        "文件类型": "npy",
        "shape": str(getattr(arr, "shape", "-")),
        "dtype": str(getattr(arr, "dtype", "-")),
    }
    if isinstance(arr, np.ndarray) and arr.size > 0 and np.issubdtype(arr.dtype, np.number):
        info.update(
            {
                "min": f"{float(np.min(arr)):.6f}",
                "max": f"{float(np.max(arr)):.6f}",
                "mean": f"{float(np.mean(arr)):.6f}",
                "std": f"{float(np.std(arr)):.6f}",
            }
        )
    return info


def gather_roi_contribution(roi_dir: Path) -> Tuple[pd.DataFrame, str]:
    rois = ["VO", "V1", "V2", "V3", "V3ab", "PHC", "MT", "MST", "LO", "IPS", "hV4"]
    records = []
    missing = []

    for roi in rois:
        candidates = list(roi_dir.rglob(f"{roi}.npy"))
        if not candidates:
            missing.append(roi)
            continue

        p = candidates[0]
        data = np.load(p, allow_pickle=True)
        if isinstance(data, np.ndarray) and data.size > 0 and np.issubdtype(data.dtype, np.number):
            score = float(np.mean(np.abs(data)))
            voxels = int(data.shape[1]) if data.ndim >= 2 else int(data.shape[0])
        else:
            score = 0.0
            voxels = 0
        records.append({"ROI": roi, "贡献分数": score, "体素数": voxels, "文件": str(p)})

    if not records:
        demo = pd.DataFrame(
            {
                "ROI": rois,
                "贡献分数": np.linspace(0.15, 0.02, len(rois)),
                "体素数": np.linspace(800, 120, len(rois)).astype(int),
                "文件": ["数据演示"] * len(rois),
            }
        )
        return demo, "数据演示"

    df = pd.DataFrame(records).sort_values("贡献分数", ascending=False)
    note = ""
    if missing:
        note = f"缺失 ROI: {', '.join(missing)}"
    return df, note


with st.sidebar:
    st.header("运行配置")
    project_root = Path(st.text_input("原项目根目录", value=str(project_root_default))).resolve()
    python_exec = st.text_input("Python 可执行文件", value="python")

    st.markdown("---")
    st.header("扫描配置")
    auto_refresh_artifacts = st.checkbox("自动刷新产物", value=True)
    artifact_limit = st.slider("最多扫描产物数量", min_value=100, max_value=3000, value=600, step=100)

    st.markdown("---")
    st.header("成果图配置")
    achievement_dir = Path(st.text_input("成果图目录", value=str(default_achievement_dir))).resolve()
    achievement_dir.mkdir(parents=True, exist_ok=True)

stages = default_stages()
init_stage_status(stages)
output_counts = estimate_stage_outputs(project_root, stages)

stage_states = list(st.session_state.stage_status.values())
summary_cols = st.columns(5)
summary_cols[0].metric("总阶段", len(stages))
summary_cols[1].metric("成功", sum(1 for s in stage_states if s == "success"))
summary_cols[2].metric("失败", sum(1 for s in stage_states if s == "failed"))
summary_cols[3].metric("运行中", sum(1 for s in stage_states if s == "running"))
summary_cols[4].metric("上次运行", st.session_state.last_run_time or "-")

stage_status_badges(stages)

main_tabs = st.tabs([
    "🚀 流程执行",
    "🧹 预处理数据集",
    "🧠 脑区贡献热力图",
    "🏆 成果图模块",
    "🗂️ 产物中心",
    "📜 运行记录",
])

with main_tabs[0]:
    st.subheader("流程图（阶段-产出关联）")
    render_flow_graph_with_outputs(stages, output_counts)

    st.subheader("流程分组概览")
    groups = pipeline_summary(stages)
    for cat, cat_stages in groups.items():
        with st.expander(f"{cat}（{len(cat_stages)}个步骤）", expanded=True):
            for idx, stage in enumerate(cat_stages, start=1):
                script_path = project_root / stage.script
                exists = "✅" if script_path.exists() else "❌"
                state = status_cn(st.session_state.stage_status.get(stage.key, "idle"))
                st.markdown(f"**{idx}. {stage.name}** | 脚本: {exists} | 状态: `{state}` | 产出文件估计: `{output_counts.get(stage.key, 0)}`")
                st.code(f"{python_exec} {shlex.quote(str(script_path))}", language="bash")

    st.subheader("执行控制")
    all_stage_keys = [s.key for s in stages]
    selected_keys = st.multiselect(
        "选择要执行的步骤（按顺序）",
        options=all_stage_keys,
        default=all_stage_keys,
        format_func=lambda x: next(s.name for s in stages if s.key == x),
    )

    c1, c2, c3 = st.columns([2, 2, 2])
    with c1:
        run_all = st.button("开始执行", type="primary", use_container_width=True)
    with c2:
        reset_status = st.button("重置状态", use_container_width=True)
    with c3:
        clear_history = st.button("清空记录", use_container_width=True)

    if reset_status:
        st.session_state.stage_status = {s.key: "idle" for s in stages}
        st.session_state.stage_elapsed = {}
        st.success("阶段状态已重置。")

    if clear_history:
        st.session_state.run_history = []
        st.success("运行记录已清空。")

    if run_all:
        st.session_state.last_run_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if not selected_keys:
            st.warning("请至少选择一个阶段。")
        else:
            total = len(selected_keys)
            done = 0
            progress = st.progress(0, text="准备执行...")

            for stage in stages:
                if stage.key not in selected_keys:
                    st.session_state.stage_status[stage.key] = "skipped"
                    continue

                st.markdown("---")
                st.markdown(f"### 运行中：{stage.name}")
                cmd = build_command(python_exec=python_exec, project_root=project_root, stage=stage)
                st.code(" ".join(shlex.quote(part) for part in cmd), language="bash")

                st.session_state.stage_status[stage.key] = "running"
                stage_start = time.perf_counter()
                render_flow_graph_with_outputs(stages, output_counts)

                stdout_box = st.empty()
                stderr_box = st.empty()
                out_lines: List[str] = []
                err_lines: List[str] = []
                exit_code = -1

                try:
                    for kind, line in stream_process(cmd, cwd=project_root):
                        if kind == "stdout":
                            out_lines.append(line)
                            stdout_box.code("\n".join(out_lines[-300:]), language="text")
                        elif kind == "stderr":
                            err_lines.append(line)
                            stderr_box.code("\n".join(err_lines[-300:]), language="text")
                        elif kind == "exit":
                            exit_code = int(line)

                    elapsed = time.perf_counter() - stage_start
                    st.session_state.stage_elapsed[stage.key] = elapsed
                    status = "success" if exit_code == 0 else "failed"
                    st.session_state.stage_status[stage.key] = status
                    st.session_state.run_history.append(
                        {
                            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "stage": stage.name,
                            "category": stage.category,
                            "elapsed": elapsed,
                            "command": " ".join(shlex.quote(part) for part in cmd),
                            "exit_code": exit_code,
                            "status": status,
                            "source": "真实运行",
                            "stdout_tail": "\n".join(out_lines[-30:]),
                            "stderr_tail": "\n".join(err_lines[-30:]),
                        }
                    )

                    done += 1
                    progress.progress(min(done / total, 1.0), text=f"已完成 {done}/{total}")

                    if status == "success":
                        st.success(f"{stage.name} 执行完成，用时 {elapsed:.2f}s")
                    else:
                        st.error(f"{stage.name} 执行失败，退出码：{exit_code}，用时 {elapsed:.2f}s")
                        render_flow_graph_with_outputs(stages, output_counts)
                        st.stop()

                except Exception:
                    elapsed = time.perf_counter() - stage_start
                    st.session_state.stage_elapsed[stage.key] = elapsed
                    st.session_state.stage_status[stage.key] = "failed"
                    st.error(f"{stage.name} 执行异常：\n{traceback.format_exc()}")
                    render_flow_graph_with_outputs(stages, output_counts)
                    st.stop()

            progress.progress(1.0, text="流程执行结束")

with main_tabs[1]:
    st.subheader("预处理数据集")
    data_dir = Path(st.text_input("预处理数据目录", value=str(project_root / "data"))).resolve()

    if not data_dir.exists():
        st.error("目录不存在，请检查路径。")
    else:
        np_files = list(data_dir.rglob("*.npy")) + list(data_dir.rglob("*.npz"))
        st.metric("发现预处理文件", len(np_files))

        if np_files:
            rows = []
            for p in sorted(np_files, key=lambda x: x.stat().st_mtime, reverse=True)[:300]:
                rows.append(
                    {
                        "文件": str(p.relative_to(data_dir)),
                        "大小(KB)": round(p.stat().st_size / 1024, 2),
                        "修改时间": datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            selected = st.selectbox(
                "导入预处理数据文件",
                options=[str(p) for p in np_files],
                index=0,
            )
            if st.button("导入并分析", use_container_width=True):
                st.session_state.imported_dataset = selected

            if st.session_state.imported_dataset:
                selected_path = Path(st.session_state.imported_dataset)
                if selected_path.exists():
                    st.success(f"已导入：{selected_path}")
                    try:
                        info = inspect_array_file(selected_path)
                        info_df = pd.DataFrame([{"字段": k, "值": v} for k, v in info.items()])
                        st.table(info_df)
                    except Exception as e:
                        st.error(f"读取失败：{e}")
        else:
            st.caption("示例数据")
            demo_df = pd.DataFrame(
                [
                    {"文件": "demo_trn_images.npy", "大小(KB)": 128.4, "修改时间": "2026-04-01 10:00:00"},
                    {"文件": "demo_val_images.npy", "大小(KB)": 64.2, "修改时间": "2026-04-01 10:02:00"},
                    {"文件": "demo_fmri_voxel.npy", "大小(KB)": 512.6, "修改时间": "2026-04-01 10:05:00"},
                ]
            )
            st.dataframe(demo_df, use_container_width=True, hide_index=True)

with main_tabs[2]:
    st.subheader("脑区贡献热力图分析")
    roi_dir = Path(st.text_input("ROI 数据目录", value=str(project_root / "data" / "response_data"))).resolve()

    if st.button("计算脑区贡献", use_container_width=True):
        df_roi, note = gather_roi_contribution(roi_dir)
        if df_roi.empty:
            st.warning(note)
        else:
            if note:
                st.info(note)

            st.dataframe(df_roi, use_container_width=True, hide_index=True)

            heat = df_roi[["ROI", "贡献分数"]].copy()
            heat = heat.set_index("ROI").T

            fig, ax = plt.subplots(figsize=(10, 2.8))
            im = ax.imshow(heat.values, cmap="YlOrRd", aspect="auto")
            ax.set_xticks(np.arange(len(heat.columns)))
            ax.set_xticklabels(list(heat.columns), rotation=45, ha="right")
            ax.set_yticks([0])
            ax.set_yticklabels(["贡献分数"])

            for j, roi in enumerate(heat.columns):
                val = float(heat.iloc[0, j])
                ax.text(j, 0, f"{val:.3f}", ha="center", va="center", color="black", fontsize=9)

            ax.set_title("脑区贡献热力图（基于 ROI 数值的平均绝对值）")
            fig.colorbar(im, ax=ax, fraction=0.025, pad=0.04)
            st.pyplot(fig)

with main_tabs[3]:
    st.subheader("成果图模块")
    st.code(str(achievement_dir), language="text")
    st.caption("请将成果图文件手动放入该目录，页面会自动读取。")

    achievement_images: List[Path] = []
    for pattern in ("*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp"):
        achievement_images.extend(achievement_dir.glob(pattern))
    achievement_images.sort(key=lambda p: p.stat().st_mtime, reverse=True)

    if achievement_images:
        st.write(f"当前成果图：{len(achievement_images)} 张")
        cols = st.columns(4)
        for i, img in enumerate(achievement_images[:80]):
            with cols[i % 4]:
                st.image(str(img), caption=img.name, use_container_width=True)
    else:
        st.caption("示例数据")
        demo_cols = st.columns(3)
        for i in range(3):
            sample = np.zeros((220, 220, 3), dtype=np.uint8)
            sample[..., 0] = 60 + i * 40
            sample[..., 1] = 90 + i * 30
            sample[..., 2] = 130 + i * 20
            demo_cols[i].image(sample, caption=f"demo_result_{i+1}.png", use_container_width=True)

with main_tabs[4]:
    st.subheader("产物中心（分类展示）")
    artifact_patterns = [
        "*.npy", "*.npz", "*.csv",
        "*.pt", "*.pth", "*.ckpt", "*.pickle", "*.pkl",
        "*.json", "*.yaml", "*.yml", "*.txt", "*.log",
    ]

    left, right = st.columns([3, 1])
    with left:
        keyword = st.text_input("文件名关键词过滤（可选）", value="")
    with right:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        manual_refresh = st.button("刷新列表", use_container_width=True)

    if auto_refresh_artifacts or manual_refresh:
        artifacts = discover_artifacts(project_root, artifact_patterns, max_items=artifact_limit)
    else:
        artifacts = []

    if keyword:
        artifacts = [p for p in artifacts if keyword.lower() in p.name.lower()]

    if artifacts:
        classified = classify_artifacts(artifacts)
        summary = st.columns(4)
        summary[0].metric("总产物", len(artifacts))
        summary[1].metric("数组", len(classified.get("数组/表格数据", [])))
        summary[2].metric("模型", len(classified.get("模型与权重", [])))
        summary[3].metric("日志", len(classified.get("日志与配置", [])))

        tab_names = list(classified.keys())
        tabs = st.tabs(tab_names)

        for idx, tab_name in enumerate(tab_names):
            with tabs[idx]:
                paths = classified[tab_name]
                st.write(f"{tab_name}：{len(paths)} 个")
                for p in paths[:300]:
                    try:
                        rel = p.relative_to(project_root)
                    except Exception:
                        rel = p
                    meta = f"{p.stat().st_size / 1024:.1f} KB | {datetime.fromtimestamp(p.stat().st_mtime).strftime('%Y-%m-%d %H:%M:%S')}"
                    st.text(f"{rel} | {meta}")
    else:
        st.caption("示例数据")
        demo_classified = {
            "数组/表格数据": [
                "demo/features/trn_clip.npy | 1024.0 KB | 2026-04-01 11:00:00",
                "demo/features/val_clip.npy | 512.0 KB | 2026-04-01 11:05:00",
            ],
            "模型与权重": [
                "demo/models/fastl2_n_feat_450.pickle | 256.0 KB | 2026-04-01 11:10:00",
                "demo/models/reconstruction.ckpt | 4096.0 KB | 2026-04-01 11:15:00",
            ],
            "日志与配置": [
                "demo/logs/train.log | 24.0 KB | 2026-04-01 11:20:00",
                "demo/config/v1-inference.yaml | 3.5 KB | 2026-04-01 11:22:00",
            ],
        }
        demo_tabs = st.tabs(list(demo_classified.keys()))
        for i, key in enumerate(demo_classified.keys()):
            with demo_tabs[i]:
                for line in demo_classified[key]:
                    st.text(line)

with main_tabs[5]:
    st.subheader("运行记录")

    if st.session_state.run_history:
        elapsed_total = sum(float(r.get("elapsed", 0)) for r in st.session_state.run_history)
        st.metric("累计执行时长（秒）", f"{elapsed_total:.2f}")

        for i, record in enumerate(reversed(st.session_state.run_history), start=1):
            with st.expander(
                f"#{i} {record['time']} | {record['category']} | {record['stage']} | {record['status']} | exit={record['exit_code']} | {record.get('source', '真实运行')}"
            ):
                st.code(record["command"], language="bash")
                st.text(f"耗时：{record.get('elapsed', 0):.2f} 秒")
                if record["stdout_tail"]:
                    st.markdown("**stdout (tail)**")
                    st.code(record["stdout_tail"], language="text")
                if record["stderr_tail"]:
                    st.markdown("**stderr (tail)**")
                    st.code(record["stderr_tail"], language="text")
    else:
        st.caption("示例数据")
        demo_records = [
            {
                "time": "2026-04-01 09:00:12",
                "category": "特征提取",
                "stage": "语义特征提取",
                "status": "success",
                "exit_code": 0,
                "elapsed": 12.31,
                "source": "数据演示",
                "command": "python Feature extractor/Semantic_feature_extraction.py",
                "stdout_tail": "extract done",
                "stderr_tail": "",
            },
            {
                "time": "2026-04-01 09:02:48",
                "category": "图像重建",
                "stage": "图像重建",
                "status": "success",
                "exit_code": 0,
                "elapsed": 35.27,
                "source": "演示数据(Demo)",
                "command": "python Image reconstruction/Reconstruction.py",
                "stdout_tail": "reconstruction done",
                "stderr_tail": "",
            },
        ]
        for i, record in enumerate(demo_records, start=1):
            with st.expander(
                f"#{i} {record['time']} | {record['category']} | {record['stage']} | {record['status']} | exit={record['exit_code']} | {record['source']}"
            ):
                st.code(record["command"], language="bash")
                st.text(f"耗时：{record['elapsed']:.2f} 秒")
                st.markdown("**stdout (tail)**")
                st.code(record["stdout_tail"], language="text")
