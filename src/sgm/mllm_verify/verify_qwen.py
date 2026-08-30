# -*- coding: utf-8 -*-
# pyright: reportMissingImports=false
# """
# verify_qwen.py

# 用途：
# - 读取 DINO pano-level CSV
# - 每行从 bboxes_json 中取 score 最高的主框
# - 从原图裁剪该 bbox（可扩边）
# - 将 crop 图送给 Qwen3-VL 判断是否为目标物体/物理元素
# - 输出新 CSV，不剔除原图，只新增判断结果

# 示例命令（PowerShell）：
# python D:\AAG\Milano_SVI\lang2img\1.3_Clean\verify_bench_qwen.py `
#   --input_csv "D:\AAG\Milano_SVI\lang2img\1.2_DINO\DINO_M5_out\M5_DINO_bench.csv" `
#   --output_csv "D:\AAG\Milano_SVI\lang2img\1.3_Clean\1.3_output_M5.csv" `
#   --prompt_file "D:\AAG\Milano_SVI\lang2img\1.3_Clean\prompt.txt" `
#   --schema_file "D:\AAG\Milano_SVI\lang2img\1.3_Clean\output.json" `
#   --model_name "Qwen/Qwen3-VL-2B-Instruct" `
#   --crop_expand 0.10 `
#   --save_crops `
#   --crop_dir "D:\AAG\Milano_SVI\lang2img\1.3_Clean\M5_qwen_crops"

# 依赖：
# pip install pandas pillow tqdm torch transformers

# 说明：
# 1. 代码假设 Qwen3_2B_VL 可以通过 HuggingFace Transformers 加载。
# 2. 如果你本地模型的真实路径不是 "Qwen3_2B_VL"，把 --model_name 改成实际路径即可。
# 3. 这个脚本尽量写得稳健，但不同版本 transformers / Qwen VL 接口可能略有差异。
# """

import os
import re
import ast
import json
import math
import argparse
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
from transformers import AutoProcessor

# 尝试兼容不同 transformers 版本
try:
    from transformers import AutoModelForImageTextToText
    MODEL_CLASS = AutoModelForImageTextToText
except Exception:
    try:
        from transformers import AutoModelForVision2Seq
        MODEL_CLASS = AutoModelForVision2Seq
    except Exception:
        from transformers import AutoModelForCausalLM
        MODEL_CLASS = AutoModelForCausalLM


def load_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_bboxes_json(s):
    """
    将 csv 里的 bboxes_json 字段解析为 list[dict]
    支持：
    - 标准 JSON 字符串
    - 类 Python list/dict 字符串
    """
    if pd.isna(s):
        return []

    if isinstance(s, list):
        return s

    s = str(s).strip()
    if not s:
        return []

    # 先尝试 json
    try:
        data = json.loads(s)
        if isinstance(data, list):
            return data
    except Exception:
        pass

    # 再尝试 ast.literal_eval
    try:
        data = ast.literal_eval(s)
        if isinstance(data, list):
            return data
    except Exception:
        pass

    return []


def pick_main_bbox(bboxes):
    """
    每个图像只取一个主框：
    默认取 score 最高的 bbox
    """
    if not bboxes:
        return None

    def safe_score(b):
        try:
            return float(b.get("score", -1))
        except Exception:
            return -1

    return max(bboxes, key=safe_score)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def expand_bbox(x1, y1, x2, y2, img_w, img_h, expand_ratio=0.10):
    """
    对 bbox 按比例扩边，保留少量上下文
    """
    bw = x2 - x1
    bh = y2 - y1

    ex = bw * expand_ratio
    ey = bh * expand_ratio

    nx1 = clamp(int(math.floor(x1 - ex)), 0, img_w - 1)
    ny1 = clamp(int(math.floor(y1 - ey)), 0, img_h - 1)
    nx2 = clamp(int(math.ceil(x2 + ex)), 1, img_w)
    ny2 = clamp(int(math.ceil(y2 + ey)), 1, img_h)

    # 防止异常框
    if nx2 <= nx1:
        nx2 = min(img_w, nx1 + 1)
    if ny2 <= ny1:
        ny2 = min(img_h, ny1 + 1)

    return nx1, ny1, nx2, ny2


def crop_main_bbox(img_path, bbox, expand_ratio=0.10):
    """
    从原图裁剪主框
    返回：
    - crop_image (PIL.Image)
    - crop_box_xyxy
    """
    image = Image.open(img_path).convert("RGB")
    img_w, img_h = image.size

    x1 = float(bbox["x1"])
    y1 = float(bbox["y1"])
    x2 = float(bbox["x2"])
    y2 = float(bbox["y2"])

    x1, y1, x2, y2 = expand_bbox(x1, y1, x2, y2, img_w, img_h, expand_ratio)
    crop = image.crop((x1, y1, x2, y2))

    return crop, (x1, y1, x2, y2)


def build_user_prompt(
    prompt_template: str,
    target_term: str,
    target_descriptions: list[str] | None = None,
    negative_descriptions: list[str] | None = None,
    intended_purpose: str = "",
    schema_dict: dict | None = None,
) -> str:
    """
    将占位符注入 prompt 模板。

    {{TARGET_TERM}}          -> target_term (e.g. "runway")
    {{TARGET_DESCRIPTIONS}}  -> 每行一条视觉描述（来自 prompt bank）
    {{INTENDED_PURPOSE}}     -> 用户真实用途/需求（可选）
    {{NEGATIVE_DESCRIPTIONS}}-> 每行一条需排除的负例描述（可选）
    {{JSON_SCHEMA}}          -> JSON schema 字符串（旧模板兼容，新模板不建议使用）
    """
    descriptions_block = ""
    if target_descriptions:
        descriptions_block = "\n".join(f"- {d.strip()}" for d in target_descriptions if d.strip())
    negative_block = ""
    if negative_descriptions:
        negative_block = "\n".join(f"- {d.strip()}" for d in negative_descriptions if d.strip())

    result = (
        prompt_template
        .replace("{{TARGET_TERM}}", target_term)
        .replace("{{TARGET_DESCRIPTIONS}}", descriptions_block)
        .replace("{{INTENDED_PURPOSE}}", intended_purpose.strip() or target_term)
        .replace("{{NEGATIVE_DESCRIPTIONS}}", negative_block)
    )

    if "{{JSON_SCHEMA}}" in result and schema_dict is not None:
        schema_str = json.dumps(schema_dict, ensure_ascii=False, indent=2)
        result = result.replace("{{JSON_SCHEMA}}", schema_str)

    return result


def extract_first_json_block(text: str):
    """
    尝试从模型输出中提取第一个 JSON 对象
    """
    if not text:
        return None

    text = text.strip()

    # 先直接整体解析
    try:
        return json.loads(text)
    except Exception:
        pass

    # 提取 markdown ```json ... ```
    fence_pattern = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
    m = fence_pattern.search(text)
    if m:
        candidate = m.group(1)
        try:
            return json.loads(candidate)
        except Exception:
            pass

    # 粗提取最外层 {...}
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start:end + 1]
        try:
            return json.loads(candidate)
        except Exception:
            pass

    return None


def normalize_output(obj):
    """
    标准化模型返回，保证最终 csv 可写
    目标字段：
    - is_target: yes / no / uncertain
    - confidence: 0~1
    - reason: str
    """
    out = {
        "is_target": "uncertain",
        "confidence": None,
        "reason": "",
    }

    if not isinstance(obj, dict):
        return out

    # Some VL models copy the JSON schema wrapper and put the actual values under
    # `properties`. Accept that shape so valid judgments are not lost.
    if "is_target" not in obj and isinstance(obj.get("properties"), dict):
        props = obj["properties"]
        if any(key in props for key in ("is_target", "confidence", "reason")):
            obj = props

    is_target = str(obj.get("is_target", obj.get("is_bench", "uncertain"))).strip().lower()
    if is_target not in {"yes", "no", "uncertain"}:
        is_target = "uncertain"

    conf = obj.get("confidence", None)
    try:
        conf = float(conf)
        conf = max(0.0, min(1.0, conf))
    except Exception:
        conf = None

    reason = str(obj.get("reason", "")).strip()

    out["is_target"] = is_target
    out["confidence"] = conf
    out["reason"] = reason
    return out


class QwenTargetVerifier:
    def __init__(self, model_name: str, device: str = None, max_new_tokens: int = 180):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        self.device = device

        print(f"[INFO] Loading processor from: {model_name}")
        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)

        print(f"[INFO] Loading model from: {model_name}")
        if self.device == "cuda":
            self.model = MODEL_CLASS.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                trust_remote_code=True,
                device_map="auto",
            )
        else:
            self.model = MODEL_CLASS.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
                trust_remote_code=True,
            ).to(self.device)

        self.model.eval()

    @torch.inference_mode()
    def infer_one(self, pil_image: Image.Image, user_prompt: str) -> str:
        """
        返回模型原始文本输出
        """
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": user_prompt},
                ],
            }
        ]

        prompt_text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.processor(
            text=[prompt_text],
            images=[pil_image],
            padding=True,
            return_tensors="pt"
        )

        if self.device == "cuda":
            inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        else:
            inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}

        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
        )

        # 只解码新生成部分
        input_len = inputs["input_ids"].shape[1]
        new_tokens = generated_ids[:, input_len:]
        output_text = self.processor.batch_decode(
            new_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )[0]

        return output_text.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", type=str, required=True, help="DINO pano-level 输入 CSV")
    parser.add_argument("--output_csv", type=str, required=True, help="输出 CSV")
    parser.add_argument("--prompt_file", type=str, required=True, help="prompt 模板 txt")
    parser.add_argument("--schema_file", type=str, required=True, help="JSON 约束 schema")
    parser.add_argument("--target_term", type=str, required=True, help="需要验证的目标物体/物理元素，例如 skyscraper / bench / tree")
    parser.add_argument("--descriptions_file", type=str, default="", help="每行一条视觉描述的 txt 文件（通常为 prompt_banks/physical/{term}_prompts.txt）")
    parser.add_argument("--negative_descriptions_file", type=str, default="", help="每行一条负例描述的 txt 文件（可选，通常为 prompt_banks/physical/{term}_negative.txt）")
    parser.add_argument("--purpose_file", type=str, default="", help="用户真实用途/需求 txt 文件（可选，通常为 prompt_banks/physical/{term}_purpose.txt）")
    parser.add_argument("--model_name", type=str, default="Qwen3_2B_VL", help="Qwen3_2B_VL 模型名或本地路径")
    parser.add_argument("--crop_expand", type=float, default=0.10, help="bbox 扩边比例")
    parser.add_argument("--save_crops", action="store_true", help="是否保存裁剪图")
    parser.add_argument("--crop_dir", type=str, default="", help="保存 crop 的文件夹")
    parser.add_argument("--limit", type=int, default=0, help="仅跑前 N 行，0 表示全部")
    args = parser.parse_args()

    input_csv = args.input_csv
    output_csv = args.output_csv
    prompt_template = load_text(args.prompt_file)
    schema_dict = load_json(args.schema_file)

    target_descriptions: list[str] = []
    if args.descriptions_file and Path(args.descriptions_file).is_file():
        raw = load_text(args.descriptions_file)
        target_descriptions = [ln for ln in raw.splitlines() if ln.strip()]
    negative_descriptions: list[str] = []
    if args.negative_descriptions_file and Path(args.negative_descriptions_file).is_file():
        raw_neg = load_text(args.negative_descriptions_file)
        negative_descriptions = [ln for ln in raw_neg.splitlines() if ln.strip()]
    intended_purpose = ""
    if args.purpose_file and Path(args.purpose_file).is_file():
        intended_purpose = load_text(args.purpose_file).strip()

    user_prompt = build_user_prompt(
        prompt_template,
        target_term=args.target_term,
        target_descriptions=target_descriptions,
        negative_descriptions=negative_descriptions,
        intended_purpose=intended_purpose,
        schema_dict=schema_dict,
    )

    print("\n" + "=" * 60)
    print("[Qwen prompt preview]")
    print(user_prompt)
    print("=" * 60 + "\n")

    if args.save_crops:
        if not args.crop_dir:
            raise ValueError("使用 --save_crops 时，必须提供 --crop_dir")
        Path(args.crop_dir).mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_csv)

    if args.limit and args.limit > 0:
        df = df.head(args.limit).copy()

    verifier = QwenTargetVerifier(model_name=args.model_name)

    results = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Verifying bbox crops with Qwen3_2B_VL"):
        out_row = row.to_dict()

        # 默认新增字段
        out_row["qwen_bbox_status"] = ""
        out_row["qwen_crop_path"] = ""
        out_row["qwen_target_term"] = args.target_term
        out_row["qwen_is_target"] = ""
        out_row["qwen_is_bench"] = ""  # backward-compatible alias; filled only when target is bench-like
        out_row["qwen_confidence"] = None
        out_row["qwen_reason"] = ""
        out_row["qwen_raw_response"] = ""
        out_row["qwen_json_ok"] = 0

        try:
            img_path = str(row["img_path"])
            if not os.path.isfile(img_path):
                out_row["qwen_bbox_status"] = f"image_not_found: {img_path}"
                results.append(out_row)
                continue

            bboxes = parse_bboxes_json(row.get("bboxes_json", ""))
            if not bboxes:
                out_row["qwen_bbox_status"] = "no_bbox_in_bboxes_json"
                results.append(out_row)
                continue

            main_bbox = pick_main_bbox(bboxes)
            if main_bbox is None:
                out_row["qwen_bbox_status"] = "failed_to_pick_main_bbox"
                results.append(out_row)
                continue

            crop_img, crop_xyxy = crop_main_bbox(
                img_path=img_path,
                bbox=main_bbox,
                expand_ratio=args.crop_expand
            )

            x1, y1, x2, y2 = crop_xyxy
            out_row["qwen_main_bbox_x1"] = x1
            out_row["qwen_main_bbox_y1"] = y1
            out_row["qwen_main_bbox_x2"] = x2
            out_row["qwen_main_bbox_y2"] = y2
            out_row["qwen_main_bbox_score"] = main_bbox.get("score", None)
            out_row["qwen_main_bbox_label"] = main_bbox.get("label", "")
            out_row["qwen_main_bbox_area_ratio"] = main_bbox.get("area_ratio", None)

            # 保存 crop 方便你后期人工复查
            if args.save_crops:
                pano_id = str(row.get("pano_id", f"row_{idx}"))
                best_yaw = str(row.get("best_yaw", "na"))
                crop_name = f"{idx:06d}_{pano_id}_{best_yaw}_crop.jpg"
                crop_path = str(Path(args.crop_dir) / crop_name)
                crop_img.save(crop_path, quality=95)
                out_row["qwen_crop_path"] = crop_path

            raw_text = verifier.infer_one(crop_img, user_prompt)
            out_row["qwen_raw_response"] = raw_text

            parsed = extract_first_json_block(raw_text)
            norm = normalize_output(parsed)

            if parsed is not None:
                out_row["qwen_json_ok"] = 1

            out_row["qwen_is_target"] = norm["is_target"]
            if args.target_term.strip().lower() in {"bench", "benches", "public seating", "seat", "seating"}:
                out_row["qwen_is_bench"] = norm["is_target"]
            out_row["qwen_confidence"] = norm["confidence"]
            out_row["qwen_reason"] = norm["reason"]
            out_row["qwen_bbox_status"] = "ok"

        except Exception as e:
            out_row["qwen_bbox_status"] = f"error: {repr(e)}"

        results.append(out_row)

    out_df = pd.DataFrame(results)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"[DONE] saved to: {output_csv}")


if __name__ == "__main__":
    main()