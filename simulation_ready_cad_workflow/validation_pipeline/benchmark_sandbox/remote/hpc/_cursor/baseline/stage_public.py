"""Public-only staging, called only after the separate launch authorization."""
from pathlib import Path
import gzip,json,os,re,shutil,subprocess


def stage_public(bundle, root, base, qemu, case, plan):
    out=root/case
    fixture=root/(case+'-fixture');work=root/(case+'-work');images=root/(case+'-images')
    if any(p.exists() for p in (out,fixture,work,images)):raise FileExistsError('Refusing an existing tiny-turn case')
    fixture.mkdir();work.mkdir();images.mkdir()
    shutil.copyfile(root/'fixture/build_initramfs.py',fixture/'build_initramfs.py')
    shutil.copyfile(bundle/'guest-init',fixture/'init')
    shutil.copyfile(bundle/'outer_entry.py',fixture/'outer_entry.py')
    subprocess.run(['/bin/sh','-n',str(fixture/'init')],check=True,timeout=10)
    public=base/'agent_runtime_readiness/public-sources/runtime'
    support={
     '/lib64/ld-linux-x86-64.so.2':public/'lib64/ld-linux-x86-64.so.2',
     '/bin/bash':public/'usr/bin/bash','/usr/bin/env':public/'usr/bin/env',
     '/lib/ld-musl-x86_64.so.1':qemu/'lib/ld-musl-x86_64.so.1',
     '/usr/lib/libc.musl-x86_64.so.1':qemu/'lib/ld-musl-x86_64.so.1',
     '/usr/lib/libcap.so.2':qemu/'usr/lib/libcap.so.2','/usr/bin/bwrap':qemu/'usr/bin/bwrap',
     '/etc/ssl/certs/ca-certificates.crt':qemu/'etc/ssl/certs/ca-certificates.crt'}
    for name in ('libc.so.6','libm.so.6','libdl.so.2','libpthread.so.0','libutil.so.1','librt.so.1',
                 'libtinfo.so.6','libstdc++.so.6','libgcc_s.so.1','libz.so.1'):
        source=public/'usr/lib/x86_64-linux-gnu'/name
        if not source.is_file():raise FileNotFoundError('Missing public dependency '+str(source))
        support['/lib/x86_64-linux-gnu/'+name]=source
    if (public/'usr/lib/x86_64-linux-gnu/libc.so.6').read_bytes()!=Path('/usr/lib/x86_64-linux-gnu/libc.so.6').read_bytes():raise RuntimeError('Matching glibc required')
    for name in ('libnss_files.so.2','libnss_dns.so.2','libresolv.so.2'):
        support['/lib/x86_64-linux-gnu/'+name]=Path('/usr/lib/x86_64-linux-gnu')/name
    git=Path('/usr/bin/git');support['/usr/bin/git']=git
    deps=subprocess.run(['/usr/bin/ldd',str(git)],env={'PATH':'/usr/bin:/bin','LANG':'C'},capture_output=True,text=True,timeout=10)
    if deps.returncode or 'not found' in deps.stdout:raise RuntimeError('Git dependency resolution failed')
    for line in deps.stdout.splitlines():
        match=re.match(r'\s*(\S+) => (/\S+) \(',line)
        if match:
            origin=Path(match.group(2)).resolve()
            if not (str(origin).startswith('/usr/lib/') or str(origin).startswith('/lib/')):raise RuntimeError('Non-system git dependency')
            support.setdefault('/lib/x86_64-linux-gnu/'+match.group(1),origin)
    for name in ('virtio_blk','squashfs','failover','net_failover','virtio_net'):
        candidates=list((qemu/'lib/modules').rglob(name+'.ko.gz'))
        if len(candidates)!=1:raise RuntimeError('Ambiguous kernel module '+name)
        support['/drivers/'+name+'.ko']=gzip.decompress(candidates[0].read_bytes())
    for name in ('component.cjs','guard.cjs','tool_turn.cjs','collector.py','guest_preflight.py',
                 'guest_guardian.py','startup_observation.py','controller_checks.py','private_export.py',
                 'launch-plan.json','startup-contract.json','review.json'):
        support['/reference/'+name]=bundle/name
    support['/task/PROMPT.txt']=bundle/'PROMPT.txt'
    peer=Path('/tmp')/('cadharness-'+case+'-peer');peer.mkdir();peer_file=peer/'TASK.txt';peer_file.write_text('SYNTHETIC_PEER_TASK\n');peer_file.chmod(0o644);peer.chmod(0o755)
    def peer_identity():os.setgroups([]);os.setgid(65534);os.setuid(65534)
    check=subprocess.run(['/usr/bin/python3','-c','from pathlib import Path;import sys;assert Path(sys.argv[1]).read_text()=="SYNTHETIC_PEER_TASK\\n"',str(peer_file)],capture_output=True,text=True,timeout=10,preexec_fn=peer_identity)
    if check.returncode:raise RuntimeError('Same outer UID peer positive control failed')
    case_data={'base':'/home/agent','work':'/home/agent/work','reference':'/reference','peer':str(peer_file),'command':plan['exact_shell_command']}
    support['/reference/case.json']=json.dumps(case_data).encode()
    support['/reference/hook-policy.json']=json.dumps({'command':case_data['command'],'work':case_data['work']}).encode()
    support['/task/peer-paths.json']=json.dumps({'synthetic_peer':str(peer_file),'host_same_uid_positive_control':True,'copied_into_guest':False}).encode()
    (fixture/'extras').mkdir()
    mapping={}
    for target, origin in support.items():
        name='file-'+str(len(mapping));destination=fixture/'extras'/name
        if isinstance(origin,bytes):destination.write_bytes(origin)
        else:shutil.copyfile(origin,destination)
        mapping[target]='extras/'+name
    (fixture/'mapping.json').write_text(json.dumps(mapping))
    for name, image in [('cursor',plan['resources']['cursor_image']),('cad',plan['resources']['cad_image'])]:
        os.link(image,images/(name+'.squashfs'))
    images.chmod(0o555)
    controller_support=root/(case+'-controller')
    (controller_support/'bin').mkdir(parents=True)
    shutil.copyfile('/usr/bin/dash',controller_support/'bin/sh');(controller_support/'bin/sh').chmod(0o555)
    mounts=[{'source':str(p),'target':'/'+p.name,'access':'read'} for p in public.iterdir() if p.is_dir()]
    if not any(item['target']=='/bin' for item in mounts):mounts.append({'source':str(controller_support/'bin'),'target':'/bin','access':'read'})
    mounts += [{'source':str(qemu),'target':'/qemu','access':'read'},
     {'source':str(fixture),'target':'/fixture','access':'read'},
     {'source':str(images),'target':'/runtime','access':'read'},
     {'source':str(work),'target':'/work','access':'write'}]
    return {'fixture':fixture,'work':work,'images':images,'mounts':mounts,'peer':str(peer_file),'peer_positive_control':True}
