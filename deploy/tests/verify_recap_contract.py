"""Actual packaged tokenizer/transforms versus the delivered RECAP adapter; no devices."""
import argparse
import ast
import copy
import dataclasses
import json
from pathlib import Path
import numpy as np
from runtime_policy import ROOT, load_contract, make_transforms, sample_observation
from openpi import transforms
from robot_inference.recap import RecapTokenize
from robot_inference.tasks import activate_task, validation_directory, task_fingerprint
from robot_inference.preflight import implementation_fingerprint


def main():
    p=argparse.ArgumentParser();p.add_argument('--task',required=True);args=p.parse_args()
    deployment=activate_task(ROOT,args.task,recap=True)
    _,profile,spec,model,_,stats=load_contract('rtc')
    inputs,outputs=make_transforms(spec,model,stats)
    tokenizer=next(t.tokenizer for t in inputs if isinstance(t,RecapTokenize))
    tree=ast.parse((Path(deployment['task_directory'])/'run_recap.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='RecapTokenize')
    namespace=dict(dataclasses=dataclasses,np=np)
    exec(compile(ast.Module(body=[cls],type_ignores=[]),'<delivered-recap>','exec'),namespace)
    condition=deployment['advantage_condition']
    reference=namespace['RecapTokenize'](tokenizer,condition)
    index=next(i for i,t in enumerate(inputs) if isinstance(t,RecapTokenize))
    obs=sample_observation();rng=np.random.default_rng(42)
    for i in range(100):
        data=copy.deepcopy(obs)
        if i:data[spec.state_key][:6]+=rng.normal(0,.05,6)
        before=transforms.compose(inputs[:index])(data)
        actual=inputs[index](copy.deepcopy(before));expected=reference(copy.deepcopy(before))
        np.testing.assert_array_equal(actual['tokenized_prompt'],expected['tokenized_prompt'])
        np.testing.assert_array_equal(actual['tokenized_prompt_mask'],expected['tokenized_prompt_mask'])
        padded=transforms.compose(inputs[index+1:])(actual)
        assert padded['state'].shape==(32,)
    encoded=transforms.compose(inputs)(copy.deepcopy(obs))
    decoded=tokenizer._tokenizer.decode(encoded['tokenized_prompt'][encoded['tokenized_prompt_mask']].tolist())
    assert f'Task: {deployment["prompt"]}, State:' in decoded
    assert f';\nAdvantage: {condition};\nAction: ' in decoded
    result=dict(passed=True,task_name=deployment['task_name'],task_fingerprint=task_fingerprint(ROOT),states_compared=100,decoded_prompt=decoded,checkpoint_step=profile['step'],
        normalized_state_before_padding=7,model_state_dim=32,token_budget=model.max_token_len,advantage_condition=condition,
        hardware_accessed=False,implementation_fingerprint=implementation_fingerprint(ROOT))
    (validation_directory(ROOT)/'recap_contract_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
