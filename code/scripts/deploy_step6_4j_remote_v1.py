import getpass,json,paramiko
HOST='connect.nmb2.seetacloud.com';PORT=18448;REMOTE='/root/autodl-tmp/pi-jwm-step6-3d';GATE='46ec141'
u=input('SSH user: ');pw=getpass.getpass('SSH password: ');c=paramiko.SSHClient();c.load_system_host_keys();c.set_missing_host_key_policy(paramiko.AutoAddPolicy());c.connect(HOST,port=PORT,username=u,password=pw,look_for_keys=False,allow_agent=False,timeout=15,auth_timeout=15,banner_timeout=15);pw=None
def run(x):
 _,o,e=c.exec_command(x,timeout=300);v=o.read().decode();er=e.read().decode();rc=o.channel.recv_exit_status();
 if rc:raise RuntimeError(er[-3000:])
 return v.strip()
run('git -C '+REMOTE+' fetch origin');run('git -C '+REMOTE+' merge --ff-only '+GATE);head=run('git -C '+REMOTE+' rev-parse HEAD');dirty=run('git -C '+REMOTE+' status --porcelain --untracked-files=no');gpu=run('nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv,noheader');disk=run('df -BG --output=avail '+REMOTE+' | tail -1');dep=run('cd '+REMOTE+' && /root/miniconda3/envs/airfogsim/bin/python -c "import torch,osmnx,traci; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"');print(json.dumps({'HEAD':head,'tracked_clean':not dirty,'gpu':gpu,'disk':disk,'dependencies':dep},ensure_ascii=False));c.close()
