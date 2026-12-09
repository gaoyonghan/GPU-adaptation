import importlib.util,json,subprocess,sys
from pathlib import Path

def score_run(run_dir,dataset,config,project_dir,native_execution):
    entry=Path(project_dir)/"classification/evaluate.py"
    spec=importlib.util.spec_from_file_location("public_scorer",entry)
    scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)
    native=[json.loads(line) for line in (run_dir/"predictions.jsonl").read_text().splitlines()]
    dataset_info={"id":"vtsouval/utkface-cropped","split":dataset.split,"source":str(dataset.label_path),"source_sha256":dataset.manifest_sha256}
    limitations=["Local dataset is published train split; model trained on UTKFace; overlap unknown. Metrics not independent test performance."]
    bundles=[]
    gender=run_dir/"standardized_classification";gender.mkdir()
    annotations={"categories":[{"id":i,"name":config.id2label[i]} for i in range(2)],
                 "samples":[{"sample_id":name,"label":target} for name,target in dataset.samples]}
    predictions=[{"sample_id":r["image"],"prediction":r["top2"][0]["id"],
                  "topk":[x["id"] for x in r["top2"]],"scores":[x["score"] for x in r["top2"]]} for r in native]
    scorer.write(gender/"annotations.json",annotations);scorer.write(gender/"predictions.json",predictions)
    scorer.write(gender/"protocol.json",{
      "schema":scorer.SCHEMA,"evaluation":scorer.POLICY,"scoring_ready":True,
      "model":"abhilash88/age-gender-prediction","dataset":dataset_info,
      "artifact_sha256":{n:scorer.file_hash(gender/n) for n in ("annotations.json","predictions.json")},
      "completed_sample_ids":[r["sample_id"] for r in predictions],"prediction_count":len(predictions),
      "native_execution":[native_execution],"qualification":"Gender head sigmoid; Female if p>=0.5; Male otherwise.",
      "limitations":limitations})
    bundles.append(gender.name)
    for field in ("age_raw","age_reported"):
        bundle=run_dir/field;bundle.mkdir()
        scorer.write(bundle/"annotations.json",{"samples":[{"sample_id":name,"value":dataset.age_by_id[name]} for name,target in dataset.samples]})
        scorer.write(bundle/"predictions.json",[{"sample_id":r["image"],"prediction":r[field]} for r in native])
        scorer.write(bundle/"protocol.json",{
          "schema":scorer.REGRESSION_SCHEMA,"scoring_ready":True,"model":"abhilash88/age-gender-prediction",
          "dataset":dataset_info,"unit":"years","evaluation":{"output":field,
            "postprocessing":"unmodified regression output" if field=="age_raw" else "Python round to integer, clamp [0,100], as upstream helper"},
          "artifact_sha256":{n:scorer.file_hash(bundle/n) for n in ("annotations.json","predictions.json")},
          "completed_sample_ids":[r["image"] for r in native],"prediction_count":len(native),"limitations":limitations})
        bundles.append(bundle.name)
    scorer.write(run_dir/"inference_output.json",{"state":"completed","task":"classification","bundles":bundles})
    subprocess.run([sys.executable,"-I","-B",str(entry),"--run-dir",str(run_dir)],check=True)
    result=scorer.read(gender/"metrics.json")
    result["age_raw"]=scorer.read(run_dir/"age_raw/metrics.json")["metrics"]
    result["age_reported"]=scorer.read(run_dir/"age_reported/metrics.json")["metrics"]
    return result
