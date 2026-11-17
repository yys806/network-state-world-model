import getpass,json,hashlib,paramiko
HOST='connect.nmb2.seetacloud.com';PORT=29454;REMOTE='/root/autodl-tmp/pi-jwm-step6-3d';GATE='46ec141'
u=input('SSH user: ');pw=getpass.getpass('SSH password: ')
c=paramiko.SSHClient();c.load_system_host_keys();c.set_missing_host_key_policy(paramiko.AutoAddPolicy());c.connect(HOST,port=PORT,username=u,password=pw,look_for_keys=False,allow_agent=False,timeout=15,auth_timeout=15,banner_timeout=15);pw=None
def run(x):
 _,o,e=c.exec_command(x,timeout=60);v=o.read().decode();er=e.read().decode();rc=o.channel.recv_exit_status();return v.strip(),er.strip(),rc
out,err,rc=run('git -C '+REMOTE+' rev-parse HEAD && git -C '+REMOTE+' status --porcelain --untracked-files=no');gpu,ge,grc=run('nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv,noheader');disk,de,drc=run('df -BG --output=avail '+REMOTE+' | tail -1');proc,pe,prc=run("ps -eo pid,args | grep -E '([r]un_step6_4j|[s]tep6_4i_cpu|[s]tep6_4j)' || true");
print(json.dumps({'remote_head_and_status':out,'gpu':gpu,'disk':disk,'scientific_processes':proc,'errors':[err,ge,de,pe]},ensure_ascii=False));c.close()
