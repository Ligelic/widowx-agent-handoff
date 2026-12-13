"""Render the two paired v20 simulation clips. Requires Pillow and imageio[ffmpeg]."""

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

POLICIES = ("direct", "inner-monologue")
CASES = (
    ("T1", "把勺子放到毛巾上", "widowx_spoon_on_towel", 12),
    ("T2", "把茄子放进篮子", "widowx_put_eggplant_in_basket", 0),
)
BG, PANEL, LINE = "#101927", "#182538", "#334763"
WHITE, MUTED, AQUA = "#F6F8FD", "#BBCBE1", "#75E2D3"
GREEN, RED, AMBER = "#8CF1B1", "#FFA9A5", "#FFD489"
FPS = 5


def read_clip(path, expected_frames):
    # Index the known number of frames: the source stores the initial view too.
    with imageio.get_reader(path) as reader:
        if reader.get_meta_data()["fps"] != FPS or reader.count_frames() != expected_frames:
            raise ValueError(f"Unexpected frame count or FPS: {path}")
        return [
            Image.fromarray(reader.get_data(i)).resize((536, 402), Image.Resampling.LANCZOS)
            for i in range(expected_frames)
        ]


def render(case, evidence, dest, regular, bold):
    task_id, title, task, layout = case
    slug = f"{task_id.lower()}_layout{layout}"
    rows = []
    for policy in POLICIES:
        source = evidence / "seed-0" / policy / "summary.json"
        records = json.loads(source.read_text(encoding="utf-8"))["episodes"]
        rows.append(next(r for r in records if r["task"] == task and r["layout"] == layout))
    direct, agent = rows
    if (
        any(direct[k] != agent[k] for k in ("env_seed", "initial_state_sha256", "initial_rgb_sha256"))
        or any(r["exception"] for r in rows)
        or [r["success"] for r in rows] != [False, True]
    ):
        raise ValueError(f"Invalid paired improvement: {slug}")
    event = next(e for e in agent["agent_events"] if e["skill"] == "place" and e.get("changed"))
    cut = event["step"]  # Zero based; the effect is first visible on frame cut + 1.
    total = max(r["control_steps"] for r in rows)
    frames = [
        read_clip(evidence / "cases" / "source" / slug / f"{policy}.mp4", r["control_steps"] + 1)
        for policy, r in zip(POLICIES, rows)
    ]
    font = {
        k: ImageFont.truetype(str(bold if heavy else regular), size)
        for k, size, heavy in [
            ("label", 19, True), ("title", 40, True), ("panel", 26, True),
            ("fine", 18, False), ("status", 21, True), ("footer", 22, False),
        ]
    }
    base = Image.new("RGB", (1280, 720), BG)
    ink = ImageDraw.Draw(base)
    ink.text((36, 19), "WIDOWX  /  V20 配对实验", font=font["label"], fill=AQUA)
    ink.text((36, 44), f"{task_id}  {title}", font=font["title"], fill=WHITE)
    ink.text((1244, 74), f"布局 {layout:02d} · seed 0 · 5 Hz", font=font["fine"], fill=MUTED, anchor="ra")
    for x, label in ((36, "v20 直跑"), (654, "v20 + Inner Monologue 源码适配")):
        ink.rounded_rectangle((x, 110, x + 590, 625), radius=15, fill=PANEL, outline=LINE)
        ink.text((x + 24, 123), label, font=font["panel"], fill=WHITE)
        ink.text(
            (x + 27, 574), "始终输入完整任务指令" if x == 36 else "RynnBrain 视频反馈 · Qwen 选择子指令",
            font=font["fine"], fill=MUTED,
        )
    ink.text((36, 678), "同权重、同一初始场景；两边均由 OpenVLA v20 生成机械臂动作。", font=font["fine"], fill=MUTED)

    def slide(step):
        canvas = base.copy()
        draw = ImageDraw.Draw(canvas)
        for idx, (x, row) in enumerate(zip((36, 654), rows)):
            endpoint = row["control_steps"]
            canvas.paste(frames[idx][min(step, endpoint)], (x + 27, 163))
            switched = idx == 1 and step >= cut
            if step >= endpoint:
                status, color = (f"成功 · {endpoint} 步", GREEN) if row["success"] else (f"超时失败 · {endpoint} 步", RED)
            elif switched:
                status, color = "放置指令", AMBER
            else:
                status, color = "完整任务指令", AQUA
            if switched:
                draw.rectangle((x + 26, 162, x + 563, 565), outline=color, width=2)
            draw.text((x + 27, 597), status, font=font["status"], fill=color)
        draw.text(
            (36, 639), f"完成控制步：{step:02d} / {total}　·　" +
            (f"源码版在已执行 {cut} 步后切换到放置指令" if step >= cut else "两组从同一画面开始"),
            font=font["footer"], fill=AMBER if step >= cut else WHITE,
        )
        draw.text((1244, 682), "回合结束后保留末帧", font=font["fine"], fill=MUTED, anchor="ra")
        return np.asarray(canvas)

    dest.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        dest / f"{slug}_side_by_side.mp4", fps=FPS, codec="libx264", quality=None,
        output_params=["-crf", "21", "-movflags", "+faststart"], pixelformat="yuv420p",
    ) as writer:
        for step in range(total + 1):
            image = slide(step)
            copies = 11 if step in (0, total) else 6 if step == cut else 1
            for _ in range(copies):
                writer.append_data(image)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, help="Directory containing seed-0/ and cases/source/")
    parser.add_argument("output", type=Path)
    parser.add_argument("--font", type=Path, required=True, help="Regular font with Chinese glyphs")
    parser.add_argument("--bold-font", type=Path, help="Optional bold Chinese font")
    args = parser.parse_args()
    for case in CASES:
        render(case, args.evidence, args.output, args.font, args.bold_font or args.font)


if __name__ == "__main__":
    main()
