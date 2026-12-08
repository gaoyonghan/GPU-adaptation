#!/usr/bin/env bash
set -e

project=/data/lijianxu/detection/gaoyonghan
log_dir="$project/result"
evaluator="$project/../evaluate.py"

env_root=${MODEL_ENV_ROOT:-/data/lijianxu/env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}
cann_env=${ASCEND_SET_ENV:-/usr/local/Ascend/cann-8.5.0/set_env.sh}
python_bin="$env_root/bin/python"

source "$cann_env" || exit 1
source "$env_root/bin/activate" || exit 1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

mkdir -p -- "$log_dir"
status_file="$log_dir/status.tsv"
printf 'model\tstate\texit_code\toutput_root\n' > "$status_file"
printf '日志目录 %s\n' "$log_dir"

completed=0
failed=0

# 每行依次为模型名、工作目录类型、OMP_NUM_THREADS。
# model 从模型目录启动，project 从 gaoyonghan 目录启动。
# - 表示沿用环境默认的线程设置。
while read -r model scope omp_threads; do
    model_dir="$project/models/$model"
    work_dir="$model_dir"
    entry=inference.py

    if [[ "$scope" == project ]]; then
        work_dir="$project"
        entry="models/$model/inference.py"
    fi

    case "$model" in
        foduucom--product-detection-in-shelf-yolov8|\
        foduucom--thermal-image-object-detection|\
        google--owlvit-large-patch14)
            run_name=run_910b_003
            ;;
        jozhang97--deta-swin-large)
            run_name=run_910b_004
            ;;
        *)
            run_name=run_910b_002
            ;;
    esac

    output_rel="result/$run_name"
    run_dir="$model_dir/$output_rel"
    log="$log_dir/$model.log"

    printf '开始 %s，输出目录 %s\n' "$model" "$run_dir"

    rc=0
    (
        cd -- "$work_dir" || exit 1
        if [[ "$omp_threads" != - ]]; then
            export OMP_NUM_THREADS="$omp_threads"
        fi
        exec "$python_bin" "$entry" --phase full --output-root "$output_rel"
    ) </dev/null >"$log" 2>&1 || rc=$?

    if (( rc != 0 )); then
        state=inference_failed
    else
        printf '\n开始评估 %s\n' "$model" >> "$log"
        "$python_bin" "$evaluator" \
            --run-dir "gaoyonghan/models/$model/$output_rel" \
            </dev/null >>"$log" 2>&1 || rc=$?

        if (( rc == 0 )); then
            state=completed
        else
            state=evaluation_failed
        fi
    fi

    printf '%s\t%s\t%s\t%s\n' "$model" "$state" "$rc" "$run_dir" >> "$status_file"

    if (( rc == 0 )); then
        completed=$((completed + 1))
        printf '完成 %s\n' "$model"
    else
        failed=$((failed + 1))
        printf '失败 %s，状态 %s，退出码 %s，日志 %s\n' \
            "$model" "$state" "$rc" "$log" >&2
    fi
done <<'MODELS'
cmarkea--detr-layout-detection model 4
facebook--detr-resnet-50 model 4
facebook--detr-resnet-101 model 4
facebook--detr-resnet-101-dc5 model 4
foduucom--plant-leaf-detection-and-classification model -
foduucom--product-detection-in-shelf-yolov8 model 4
foduucom--stockmarket-future-prediction model 4
foduucom--stockmarket-pattern-detection-yolov8 model 4
foduucom--table-detection-and-extraction model 4
foduucom--thermal-image-object-detection model 4
google--owlv2-base-patch16 model 4
google--owlv2-base-patch16-ensemble model 4
google--owlv2-large-patch14-ensemble model 4
google--owlvit-base-patch32 model 4
google--owlvit-large-patch14 model -
hustvl--yolos-base model 4
hustvl--yolos-small model 4
hustvl--yolos-tiny model 4
IDEA-Research--grounding-dino-base model 4
IDEA-Research--grounding-dino-tiny model 4
iitolstykh--YOLO-Face-Person-Detector model 4
jameslahm--yolov10n model 4
jameslahm--yolov10x model 4
jozhang97--deta-swin-large model -
kadirnar--Yolov10 model 4
keremberke--yolov5m-license-plate model 4
keremberke--yolov5n-construction-safety model 4
keremberke--yolov5n-license-plate model 4
keremberke--yolov8m-protective-equipment-detection model 4
keremberke--yolov8s-table-extraction model 4
kittendev--YOLOv8m-smoke-detection model 4
microsoft--table-transformer-detection model 4
morsetechlab--yolov11-license-plate-detection model 4
nickmuchi--yolos-small-finetuned-license-plate-detection model 4
nvidia--nemotron-graphic-elements-v1 model 4
nvidia--nemotron-page-elements-v3 model 4
nvidia--nemotron-table-structure-v1 model 4
omlab--omdet-turbo-swin-tiny-hf model -
PaddlePaddle--PP-DocLayoutV3_safetensors model -
PekingU--rtdetr_r50vd model -
PekingU--rtdetr_r101vd_coco_o365 model -
PekingU--rtdetr_v2_r50vd model -
qihoo360--360LayoutAnalysis model -
SenseTime--deformable-detr model -
TahaDouaji--detr-doc-table-detection model -
tech4humans--yolov8s-signature-detector model -
TommyNgx--YOLOv10-Fire-and-Smoke-Detection model -
Ultralytics--YOLO11 project -
Ultralytics--YOLO26 project -
Ultralytics--YOLOv8 project -
ultralyticsplus--yolov8s project -
valentinafevu--yolos-fashionpedia project -
yainage90--fashion-object-detection project -
MODELS

printf '完成 %d 个，失败 %d 个。状态表 %s\n' "$completed" "$failed" "$status_file"
exit "$((failed > 0))"