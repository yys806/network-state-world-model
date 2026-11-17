import getpass,json,paramiko,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HOST='connect.nmb2.seetacloud.com';PORT=18448;REMOTE='/root/autodl-tmp/pi-jwm-step6-3d';GATE='46ec141';bundle=ROOT/'code/artifacts/protocols/pi_jwm_step6_4j_s_cem_gpu_pilot_v1_20261009/step6_4j.bundle'
u=input('SSH user: ');pw=getpass.getpass('SSH password: ');c=paramiko.SSHClient();c.load_system_host_keys();c.set_missing_host_key_policy(paramiko.AutoAddPolicy());c.connect(HOST,port=PORT,username=u,password=pw,look_for_keys=False,allow_agent=False,timeout=15,auth_timeout=15,banner_timeout=15);pw=None
def run(x):
 _,o,e=c.exec_command(x,timeout=300);v=o.read().decode();er=e.read().decode();rc=o.channel.recv_exit_status();
 if rc:raise RuntimeError(er[-2500:])
 return v.strip()
run('git -C '+REMOTE+' status --porcelain --untracked-files=no');target=REMOTE+'/step6_4j.bundle';s=c.open_sftp();s.put(str(bundle),target);s.close();expected=hashlib.sha256(bundle.read_bytes()).hexdigest();actual=run('sha256sum '+target).split()[0];assert actual==expected,(expected,actual);run('git -C '+REMOTE+' fetch '+target+' HEAD:refs/remotes/origin/main');run('git -C '+REMOTE+' merge --ff-only '+GATE);head=run('git -C '+REMOTE+' rev-parse HEAD');print(json.dumps({'HEAD':head,'bundle_sha256':actual,'tracked_clean':not run('git -C '+REMOTE+' status --porcelain --untracked-files=no')},ensure_ascii=False));c.close()
