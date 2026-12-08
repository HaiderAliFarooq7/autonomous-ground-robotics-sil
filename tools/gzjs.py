import re,subprocess
t=subprocess.run(['timeout','5','gz','topic','-e','-t','/m20/joint_states_gz','-n','1'],capture_output=True,text=True).stdout
d={re.search(r'name: "([^"]+)"',b).group(1):float(re.search(r'position: ([-\d.e]+)',b).group(1)) for b in t.split('joint {')[1:] if 'position' in b}
print({k:round(v,3) for k,v in d.items() if k.startswith('fl_')})
