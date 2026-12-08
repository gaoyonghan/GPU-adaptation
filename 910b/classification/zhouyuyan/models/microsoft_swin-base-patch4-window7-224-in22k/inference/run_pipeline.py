"""One native forward run, two qualified bundles, unchanged shared scoring CLI."""
import argparse,json
from pathlib import Path
import subprocess,sys

MODEL=Path(__file__).resolve().parents[1];TASK=MODEL.parents[2]
sys.path.insert(0,str(TASK))
from evaluate import load_bundle,write


def read(path):return json.loads(path.read_text())


def complete_run(output,inference_executed):
    runtime=read(MODEL/'inference/model_config.json');metadata=read(output/'execution.json')
    names=runtime['bundle_names'];bundles=[load_bundle(output/name) for name in names]
    raw=read(output/'native_predictions_all.json');excluded=read(output/'excluded_samples.json')
    ids={row['sample_id'] for row in bundles[0][0]['samples']}
    if ids!={row['sample_id'] for row in bundles[1][0]['samples']}:raise ValueError('Scored bundle identity mismatch')
    raw_ids={row['sample_id'] for row in raw};excluded_ids={row['sample_id'] for row in excluded}
    if ids & excluded_ids or ids | excluded_ids!=raw_ids or len(raw_ids)!=len(raw):raise ValueError('Input/scoring/exclusion coverage mismatch')
    e=metadata['native_execution'][0];selection=metadata['selection']
    if e['images']!=len(raw) or selection['scored_images']!=len(ids):raise ValueError('Execution counts mismatch')
    write(output/'inference_output.json',dict(state='completed',task='classification',bundles=names,
        phase='full' if selection['full_input'] else 'smoke',model=runtime['model_id'],completed_images=len(raw),
        scored_images_per_bundle=len(ids),excluded_images=len(excluded),unmapped_synsets=['n04399382'],
        origin='native_inference',inference_executed_in_this_command=inference_executed))
    write(output/'forward_timing.json',dict(images=e['images'],batch_size=e['batch_size'],timed_batches=e['timed_batches'],
        warmup_iterations=e['warmup_iterations'],total_forward_seconds=e['forward_seconds'],
        mean_forward_ms_per_batch=e['forward_seconds']/e['timed_batches']*1000,
        amortized_forward_ms_per_image=e['forward_seconds']/e['images']*1000,
        scope='synchronized native 21841-class forward only',
        excludes=['warmup','image loading','preprocessing','input transfer','class mapping','candidate ranking','scoring'],
        note='Timing includes excluded-from-scoring input images; ms/image is batch amortized.'))
    return runtime,metadata


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='npu:0');p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--warmup',type=int,default=2);p.add_argument('--limit',type=int,default=0)
    p.add_argument('--evaluate',action='store_true');p.add_argument('--prepare-only',action='store_true');a=p.parse_args()
    if not a.prepare_only:
        command=[sys.executable,'-B',str(MODEL/'inference/predict.py'),'--dataset',str(a.dataset),'--output',str(a.output),
            '--device',a.device,'--batch-size',str(a.batch_size),'--workers',str(a.workers),'--warmup',str(a.warmup),'--limit',str(a.limit)]
        subprocess.run(command,check=True)
    runtime,metadata=complete_run(a.output,not a.prepare_only)
    if a.evaluate:
        subprocess.run([sys.executable,'-B',str(TASK/'evaluate.py'),'--run-dir',str(a.output.resolve())],check=True)
        metrics={}
        for name in runtime['bundle_names']:
            bundle=read(a.output/name/'metrics.json');metrics[name]=bundle['metrics']
            print('{} | Top-1: {:.4f}% | Top-5: {:.4f}% | scored images: {}'.format(name,
                bundle['metrics']['top1_accuracy']*100,bundle['metrics']['top5_accuracy']*100,bundle['scope']['images']),flush=True)
        write(a.output/'metrics.json',dict(schema='model-eval/multibundle-summary/v1',model=runtime['model_id'],
            dataset='ImageNet2012/val',selection=metadata['selection'],metrics=metrics))
    t=read(a.output/'forward_timing.json')
    print('Mean forward: {:.4f} ms/image (all {} input images, batch-amortized)'.format(t['amortized_forward_ms_per_image'],t['images']),flush=True)
    print('Standardized output:',a.output/'inference_output.json',flush=True)


if __name__=='__main__':main()
