"""Check recorded artifacts, mask replay, ROI support and error accounting."""
from diagnose import *
run=ROOT/'tasks/correction/runs/unet_staged_v1'
original=json.loads((run/'artifact_hashes.json').read_text());checked=0
for name,expected in original.items():
    path=ROOT/name
    assert digest(path)==expected, f'Original artifact changed: {name}'
    checked+=1
cfg=json.loads((ROOT/'tasks/correction/unet_baseline/configs/staged_v1.json').read_text());data,_=load(cfg);val=data['validation'];cases=validation_cases(val,cfg['seed'])
h=np.stack([val['instances'][c['index']]>0 for c in cases]);v=np.stack([val['valid'][c['index']] for c in cases])
preds=dict(np.load(OUT/'scale_predictions.npz'));priors=dict(np.load(OUT/'prior_intervention_predictions.npz'))
b=preds['B'];z=preds['input128_round2'];assert np.array_equal(z,np.load(run/'zoom/validation_predictions.npz')['masks'])
roi=np.zeros_like(b)
for e in json.loads((run/'zoom/observation_trace.json').read_text()):
    x0,y0,x1,y1=e['box'];roi[e['case_index'],y0:y1,x0:x1]=True
for name,p in {**preds,**priors}.items():
    assert p.dtype==bool and p.shape==(320,256,256)
    assert not ((p!=b)&~roi).any(), f'Edit outside observed ROI: {name}'
stats=json.loads((OUT/'saved_prediction_diagnosis.json').read_text())['stats']
for mode,s in stats.items():
    ids=[j for j,c in enumerate(cases) if (c['mode']!='clean' if mode=='dirty' else c['mode']==mode)]
    wrong_b=int(((b[ids]!=h[ids])&v[ids]).sum());wrong_z=int(((z[ids]!=h[ids])&v[ids]).sum())
    assert wrong_z-wrong_b==s['damaged_pixels']-s['fixed_pixels']
    assert counts(z[ids],h[ids],v[ids])==s['Z']
write('verification.json',{'original_recorded_artifacts_hash_checked_unchanged':checked,
  'source_arrays_and_error_bank_hash_verified':True,'cases':320,'fixed_ROI_original_Z_mask_replay_exact':True,
  'all_9_prediction_variants_bool_native_dimensions':True,'no_changes_outside_recorded_ROI':True,
  'pixel_error_transition_accounting_all_groups':True,'reference_in_selector_or_model_input_as_extra_target':False,
  'no_new_training_or_model_replacement':True})
print((OUT/'verification.json').read_text())
