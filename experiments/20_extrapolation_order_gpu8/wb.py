import json
import wandb
ENTITY='jl16678-new-york-university'; PROJECT='aspirin-extrapolation-order'
def start(out,order,config):
    run=wandb.init(entity=ENTITY,project=PROJECT,
                   id='gpu-h200-300-order'+str(order),
                   name='order-'+str(order)+'-gpu-h200',
                   group='replay-300-gpu-h200',
                   job_type='full',resume='allow',dir=str(out),config=config,
                   settings=wandb.Settings(init_timeout=60))
    run.define_metric('frame'); run.define_metric('*',step_metric='frame')
    return run
def log(run,row):
    if run is None: return
    vals={'frame':row['step']}
    vals.update({k:v for k,v in row.items() if isinstance(v,(int,float,bool)) and k!='step'})
    run.log(vals,step=row['step'])
