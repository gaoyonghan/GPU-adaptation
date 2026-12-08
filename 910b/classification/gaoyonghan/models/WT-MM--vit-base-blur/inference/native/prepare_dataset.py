#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prepare CPU datasets or verify already generated blur Parquet files."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import zipfile
from difflib import SequenceMatcher
from pathlib import Path

import pyarrow.parquet as pq

import parquet_io
from parquet_io import ParquetWriter

WORK = Path(os.environ.get("WORK", "/root/autodl-tmp/gpu_infer"))
MODEL_DIR = Path(os.environ.get("MODEL_DIR", WORK / "models"))
DATA_DIR = Path(os.environ.get("DATA_DIR", WORK / "data"))
SCRIPT_DIR = Path(__file__).resolve().parent


def log(*a):
    print(*a, flush=True)


# ==================================================================== 167
# 数据集 style 索引 -> 模型类别索引
#   数据集 style ClassLabel: 0 Art Deco, 1 Bohemian, 2 Coastal, 3 Contemporary,
#     4 Eclectic, 5 Farmhouse, 6 Mediterranean, 7 Mid-Century Modern,
#     8 Rustic, 9 Traditional, 10 Transitional
#   模型 5 类: 0 Scandinavian / 1 bohemian / 2 coastal / 3 glamor / 4 modern
INTERIOR_KEEP = {1: 1, 2: 2, 7: 4}
MODEL_167_LABELS = {
    0: "Scandinavian furniture room style", 1: "bohemian furniture room style",
    2: "coastal furniture room style", 3: "glamor furniture room style",
    4: "modern furniture room style",
}


def _interior_raw_shards() -> list[Path]:
    raw = DATA_DIR / "interior_design"
    if not raw.is_dir():
        raise SystemExit(f"[FATAL] 原始数据集目录不存在：{raw}（先跑 fetch_assets.py --only data --items 167）")
    return sorted(raw.rglob("*.parquet"))


def row167(args) -> int:
    shards = _interior_raw_shards()
    log(f"原始分片 {len(shards)} 个：")
    for p in shards:
        log(f"  {p.name}  ({parquet_io.count_rows(p)} 行)")

    if args.inspect:
        for p in shards:
            t = pq.read_table(p)
            log(f"\n--- {p.name} ---")
            log(f"  列：{t.column_names}")
            for c in ("style", "room"):
                if c in t.column_names:
                    col = t.column(c).to_pylist()
                    dist: dict = {}
                    for v in col:
                        dist[v] = dist.get(v, 0) + 1
                    log(f"  {c} 分布：{dict(sorted(dist.items(), key=lambda kv: (kv[0] is None, kv[0])))}")
        return 0

    test = [p for p in shards if p.name.startswith("test-")]
    if not test:
        log("[WARN] 没有以 test- 开头的分片，退回用全部分片（会与训练集重叠！）")
        test = shards
    else:
        log(f"使用官方 test split：{[p.name for p in test]}")

    out_dir = DATA_DIR / "interior_3cls"
    out = out_dir / "interior_3cls.parquet"

    if args.verify:
        if not out.exists():
            log(f"[BAD] 尚未产出 {out}")
            return 1
        t = pq.read_table(out)
        labs = t.column("label").to_pylist()
        dist: dict = {}
        for v in labs:
            dist[v] = dist.get(v, 0) + 1
        log(f"[OK] {out.name}: {len(labs)} 张")
        for k in sorted(dist):
            log(f"   label={k} ({MODEL_167_LABELS.get(k, '?')}) : {dist[k]} 张")
        return 0

    log(f"\n筛类 {list(INTERIOR_KEEP)} -> 模型索引 {list(INTERIOR_KEEP.values())}，写出 {out}")
    stat: dict = {}
    with ParquetWriter(out) as w:
        for p in test:
            t = pq.read_table(p)
            cols = t.column_names
            if "style" not in cols:
                raise SystemExit(f"[FATAL] {p.name} 没有 style 列，实际列={cols}")
            imgs = t.column("image").to_pylist()
            stys = t.column("style").to_pylist()
            for b, s in zip(imgs, stys):
                if s is None:
                    continue
                s = int(s)
                if s not in INTERIOR_KEEP:
                    continue
                raw = parquet_io.image_bytes(b)
                if raw is None:
                    continue
                mid = INTERIOR_KEEP[s]
                w.add(raw, mid)
                stat[mid] = stat.get(mid, 0) + 1
    log(f"完成：{out}  共 {stat and sum(stat.values())} 张  压缩后 {out.stat().st_size/1e6:.1f} MB")
    for k in sorted(stat):
        log(f"  label={k} ({MODEL_167_LABELS.get(k, '?')}) : {stat[k]} 张")
    log(f"其中模型类别 0/3（Scandinavian/glamor）无对应数据，本次评测覆盖 3/5 类。")
    return 0


def row168(args) -> int:
    out_sd = DATA_DIR / "blur_sd21"
    out_proc = DATA_DIR / "blur_proc"

    if args.verify:
        rc = 0
        for d in (out_sd, out_proc):
            parq = sorted(d.rglob("*.parquet")) if d.is_dir() else []
            n = sum(parquet_io.count_rows(p) for p in parq)
            dist: dict = {}
            for p in parq:
                t = pq.read_table(p)
                for v in t.column("label").to_pylist():
                    dist[int(v)] = dist.get(int(v), 0) + 1
            log(f"[{'OK ' if n else 'BAD'}][{d.name}] {n} 张  分布 {dict(sorted(dist.items()))}"
                f"   (0=blurry, 1=clear)")
            if not n:
                rc = 1
        return rc

    raise SystemExit("m168 使用既有 blur_sd21 Parquet。请用 --verify 检查数据。")


# ==================================================================== 170
def _norm(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\(.*?\)", "", s)
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s


def _med_zip() -> Path:
    d = DATA_DIR / "_med_zip"
    zs = sorted(d.rglob("*.zip")) if d.is_dir() else []
    if not zs:
        raise SystemExit(f"[FATAL] 找不到 med.zip（先跑 fetch_assets.py --only data --items 170）查过目录 {d}")
    return zs[0]


def _model170_labels() -> dict[int, str]:
    cfg = MODEL_DIR / "dima806__medicinal_plants_image_detection" / "config.json"
    if not cfg.exists():
        raise SystemExit(f"[FATAL] 找不到 {cfg}")
    d = json.loads(cfg.read_text(encoding="utf-8"))
    i2l = d.get("id2label") or {}
    return {int(k): v for k, v in i2l.items()}


IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _zip_class_dirs(z: zipfile.ZipFile) -> dict[str, list[str]]:
    """按【图片所在目录的完整相对路径】归类 zip 里的图片条目。

    注意不是「第一层目录」——med.zip 的布局是 `all_dataset/<类名>/xxx.jpg`，
    按第一层归类会把 20798 张图全塞进同一个 `all_dataset` 桶里。
    这里用「文件所在目录」做 key，与映射表的 `dir` 字段
    （形如 `all_dataset/Curry Leaf-Murraya koenigii`）一一对应。
    """
    out: dict[str, list[str]] = {}
    for name in z.namelist():
        if name.endswith("/") or not name.lower().endswith(IMG_EXT):
            continue
        parts = name.split("/")
        if len(parts) < 2:
            continue
        out.setdefault("/".join(parts[:-1]), []).append(name)
    return out


def _dir_leaf(d: str) -> str:
    """`all_dataset/Curry Leaf-Murraya koenigii` -> `Curry Leaf-Murraya koenigii`。"""
    return d.rsplit("/", 1)[-1]


def row170(args) -> int:
    zp = _med_zip()
    log(f"med.zip: {zp}  ({zp.stat().st_size/1e9:.2f} GB)")

    with zipfile.ZipFile(zp) as z:
        dirs = _zip_class_dirs(z)
    leaf2dir = {_dir_leaf(d): d for d in dirs}
    log(f"图片目录 {len(dirs)} 个（按「图片所在目录」归类）")

    labels = _model170_labels()
    log(f"模型类别 {len(labels)} 个")

    if args.list:
        for k in sorted(dirs):
            log(f"  {k:<72} {len(dirs[k]):>6} 张")
        return 0

    # ---------------------------------------------------------------- suggest
    # 只做字符串归一化 + 相似度，不理解语义。170 的实际映射表是人工逐条核过的
    # （indian_170_classmap.json），这条路径留作可复核的旁证/复现用。
    if args.suggest:
        rows = []
        used: dict[int, str] = {}
        for k in sorted(dirs):
            nk = _norm(_dir_leaf(k))
            cands = []
            for idx, lab in sorted(labels.items()):
                nl = _norm(lab)
                if not nl:
                    continue
                ratio = SequenceMatcher(None, nk, nl).ratio()
                if nk == nl:
                    ratio = 1.0
                elif nk in nl or nl in nk:
                    ratio = max(ratio, 0.92)
                cands.append({"model_idx": idx, "model_label": lab, "score": round(ratio, 3)})
            cands.sort(key=lambda c: -c["score"])
            best = cands[0] if cands else None
            rows.append({
                "dataset_dir": k,
                "n_images": len(dirs[k]),
                "suggested_model_idx": best["model_idx"] if best else None,
                "suggested_model_label": best["model_label"] if best else None,
                "score": best["score"] if best else 0.0,
                "top3": cands[:3],
                "needs_review": (best is None) or (best["score"] < args.threshold),
            })
            if best is not None and best["score"] >= args.threshold:
                used.setdefault(best["model_idx"], k)

        unmapped = [i for i in sorted(labels) if i not in used]
        payload = {
            "_comment": [
                "170 的 zip 目录 -> 模型类别 候选映射（半自动，待人工确认）。",
                "suggest 只做字符串归一化 + 相似度，不理解语义，错拼/同名类必须人工过一遍：",
                "  已知易错：Curry(1) vs Curry_Leaf(10)、Guava(36) vs Gauva(31)、",
                "            Tulsi(18) vs Tulasi(46)、Bhrami(37) vs Brahmi(51)、",
                "            Doddpathre(15) vs Doddapatre(27)、Papaya(50) vs Pappaya(9)",
                "这 6 对其实是【同一个目录】：模型把同一株植物拆成了两个输出类，",
                "正式映射表因此用 mode=groups 把它们并成同一簇（indian_170_classmap.json）。",
            ],
            "zip": str(zp),
            "threshold": args.threshold,
            "model_labels": {str(k): v for k, v in sorted(labels.items())},
            "mapping": [
                {**r, "expected_model_idx": r["suggested_model_idx"] if not r["needs_review"] else None}
                for r in rows
            ],
            "model_classes_without_dataset_dir": {str(i): labels[i] for i in unmapped},
        }
        out = Path(args.classmap) if os.path.isabs(args.classmap) else SCRIPT_DIR / args.classmap
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        n_ok = sum(1 for r in rows if not r["needs_review"])
        log(f"\n候选映射已写 {out}")
        log(f"  高置信（score>={args.threshold}）{n_ok}/{len(rows)} 个目录")
        log(f"  待人工确认 {len(rows)-n_ok} 个；模型侧无对应目录的类 {len(unmapped)} 个")
        return 0

    # ---------------------------------------------------------------- apply
    if args.apply:
        cm_path = Path(args.classmap) if os.path.isabs(args.classmap) else SCRIPT_DIR / args.classmap
        if not cm_path.exists():
            raise SystemExit(f"[FATAL] 找不到映射表 {cm_path}")
        cm = json.loads(cm_path.read_text(encoding="utf-8"))
        mode = (cm.get("mode") or "perm").strip().lower()

        # 统一成 [(簇号, 簇名, [模型类别索引], 盘内目录)] —— 两种映射表格式都收
        sel: list[tuple[int, str, list[int], str]] = []
        if mode == "groups":
            for g in sorted(cm.get("groups") or [], key=lambda x: int(x["group"])):
                gi = int(g["group"])
                mids = [int(m) for m in g["model_idx"]]
                d = g["dir"] if "/" in g["dir"] else leaf2dir.get(g["dir"], g["dir"])
                sel.append((gi, g.get("label") or "/".join(labels.get(m, "?") for m in mids),
                            mids, d))
            ids = [s[0] for s in sel]
            if ids != list(range(len(sel))):
                raise SystemExit(f"[FATAL] {cm_path.name}: 簇号必须是连续的 0..{len(sel)-1}，实际开头 {ids[:8]}")
        else:
            # 旧的 v1 候选表：一条 dir -> 一个模型类，等价于每簇只有一个类
            for r in cm.get("mapping") or []:
                idx = r.get("expected_model_idx")
                if idx is None:
                    continue
                d = r["dataset_dir"]
                sel.append((len(sel), labels.get(int(idx), str(idx)), [int(idx)], d))
            if not sel:
                raise SystemExit(f"[FATAL] {cm_path.name} 里没有任何可用映射")

        # 目录存在性检查（映射表是人写的，必须逐条验证）
        bad = [s[3] for s in sel if s[3] not in dirs]
        if bad:
            for b in bad[:10]:
                hint = [k for k in leaf2dir if _norm(k) == _norm(_dir_leaf(b))]
                log(f"  [!] 目录不存在：{b}" + (f"  （同名候选：{hint[:3]}）" if hint else ""))
            raise SystemExit(f"[FATAL] {len(bad)}/{len(sel)} 个目录在 zip 里找不到，先修映射表")
        covered = {m for _, _, mids, _ in sel for m in mids}
        log(f"映射表 {cm_path.name} [{mode}]：{len(sel)} 簇，覆盖模型类 {len(covered)}/{len(labels)}")
        miss_cls = sorted(set(labels) - covered)
        if miss_cls:
            log(f"  [!] 未覆盖的模型类 {len(miss_cls)} 个：{[(i, labels[i]) for i in miss_cls]}")

        # 目录名用行号而不是类别数：模型 52 类、评测集 46 簇，叫 indian_52cls 会误导
        out_dir = DATA_DIR / "indian_170"
        out = out_dir / "indian_170.parquet"
        log(f"\n直接从 zip 流式读取（不解压），每簇最多 {args.per_class} 张 → {out}")
        log(f"  parquet 的 label 写的是【簇号 0..{len(sel)-1}】（groups 模式要求，不是模型索引）")

        rng = random.Random(args.sample_seed)
        stat: dict[int, int] = {}
        skipped = 0
        t0 = time.time()
        with zipfile.ZipFile(zp) as z, ParquetWriter(out) as w:
            for gi, gname, mids, d in sorted(sel, key=lambda s: -len(dirs.get(s[3], []))):
                members = sorted(dirs[d])
                if len(members) > args.per_class:
                    members = sorted(rng.sample(members, args.per_class))
                got = 0
                for m in members:
                    try:
                        with z.open(m) as fh:
                            raw = fh.read()
                    except Exception:  # noqa: BLE001
                        skipped += 1
                        continue
                    if not raw:
                        skipped += 1
                        continue
                    w.add(raw, gi)
                    got += 1
                stat[gi] = got
                tag = f"model[{','.join(str(m) for m in mids)}]"
                log(f"  {_dir_leaf(d):<44} -> 簇{gi:>2} {tag:<12} {gname[:34]:<36} {got:>4} 张")
        n_img = sum(stat.values())
        log(f"\n完成：{out}  {n_img} 张 / 覆盖 {len(stat)}/{len(sel)} 个簇  "
            f"用时 {time.time()-t0:.0f}s  跳过 {skipped} 张")
        empty = [g for g, c in stat.items() if c == 0]
        if empty:
            log(f"[WARN] 空簇 {empty}")
        # 顺带把「每簇张数」回写到映射表旁，便于报告引用
        side = out.with_name("indian_170_counts.json")
        side.write_text(json.dumps(
            {"n_images": n_img, "per_class_cap": args.per_class, "sample_seed": args.sample_seed,
             "counts": {str(g): stat.get(g, 0) for g, _, _, _ in sel}}, ensure_ascii=False, indent=1),
            encoding="utf-8")
        log(f"每簇张数已写 {side}")
        log(f"压缩后大小 {out.stat().st_size/1e6:.1f} MB")
        return 0

    log("[WARN] 170 需要指定动作：--list / --suggest / --apply")
    return 2


# ==================================================================== main
def main() -> int:
    ap = argparse.ArgumentParser(
        description="CPU 评测数据准备与现有 Parquet 校验",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--row", type=int, required=True, choices=[167, 168, 170])
    ap.add_argument("--inspect", action="store_true", help="167：打印原始数据集 schema/分布")
    ap.add_argument("--list", action="store_true", help="170：列出 zip 里的类目录与张数")
    ap.add_argument("--suggest", action="store_true", help="170：生成候选映射表")
    ap.add_argument("--apply", action="store_true", help="170：按确认后的映射表建评测集")
    ap.add_argument("--verify", action="store_true", help="167/168：校验已产出的评测集")
    ap.add_argument("--classmap", default="indian_170_classmap.json")
    ap.add_argument("--threshold", type=float, default=0.80, help="170 suggest 的高置信阈值")
    ap.add_argument("--per-class", type=int, default=80, help="170 每簇最多取多少张")
    ap.add_argument("--sample-seed", type=int, default=42,
                    help="170 每簇抽样的随机种子（固定后评测集可复现）")
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    log(f"WORK={WORK}  MODEL_DIR={MODEL_DIR}  DATA_DIR={DATA_DIR}")
    fn = {167: row167, 168: row168, 170: row170}[args.row]
    return fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
