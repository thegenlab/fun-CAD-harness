"""Private accepted SRT-to-TCG stdin handoff; executed only by the maintained host runner."""
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_initramfs import build_initramfs


def main():
    if len(sys.argv) != 2:
        raise ValueError('One explicit prepared fixture configuration is required')
    config = json.loads(Path(sys.argv[1]).read_text())
    extras = {target: Path(path) for target, path in config['extras'].items()}
    qemu = Path(config['runtime_base']) / 'qemu'
    archive = Path(config['archive'])
    preflight = config['preflight_only']
    if preflight:
        extras['/runtime-login/expiry-ticket.json'] = b'{"synthetic_only":true}'
        extras['/net/proxy-url'] = b'http://127.0.0.1:3128'
    else:
        proxy = urlsplit(os.environ['HTTPS_PROXY'])
        if proxy.hostname not in ('localhost', '127.0.0.1') or proxy.port != 3128:
            raise RuntimeError('Expected the existing strict SRT opaque proxy')
        userinfo = proxy.netloc.rsplit('@', 1)[0] + '@' if '@' in proxy.netloc else ''
        extras['/net/proxy-url'] = proxy._replace(netloc=userinfo + '10.0.2.100:3128').geturl().encode()
        account = sys.stdin.buffer.read(262145)
        if not 0 < len(account) <= 262144 or not isinstance(json.loads(account), dict):
            raise ValueError('Expected the one normal account document')
        extras['/runtime-login/auth.json'] = account
    os.umask(0o077)
    build_initramfs(archive, qemu / 'bin/busybox.static', extras)
    if not preflight:
        del account
    del extras
    command = [str(qemu / 'lib/ld-musl-x86_64.so.1'), '--library-path', str(qemu / 'lib') + ':' + str(qemu / 'usr/lib'),
        str(qemu / 'usr/bin/qemu-system-x86_64'), '-machine', 'microvm', '-accel', 'tcg,thread=multi', '-cpu', 'max',
        '-m', '4096', '-smp', '2', '-nodefaults', '-display', 'none', '-monitor', 'none', '-serial', 'stdio',
        '-no-reboot', '-L', str(qemu / 'usr/share/qemu'), '-bios', str(qemu / 'usr/share/qemu/bios-microvm.bin'),
        '-kernel', str(qemu / 'boot/vmlinuz-virt'), '-initrd', str(archive)]
    if preflight:
        command += ['-nic', 'none']
    else:
        relay = config['socat']
        if not Path(relay).is_file():
            raise RuntimeError('Declared original transport utility is unavailable')
        network = 'user,id=net0,ipv4=on,ipv6=off,restrict=on,guestfwd=tcp:10.0.2.100:3128-cmd:' + relay + ' STDIO TCP4:127.0.0.1:3128'
        command += ['-netdev', network, '-device', 'virtio-net-device,netdev=net0']
    command += ['-append', 'console=ttyS0 rdinit=/init panic=1 quiet']
    for name in ('cursor', 'cad'):
        command += ['-drive', 'file=' + str(Path(config['runtime_base']) / 'images' / (name + '.squashfs')) + ',if=none,id=' + name + ',format=raw,readonly=on',
                    '-device', 'virtio-blk-device,drive=' + name]
    if config.get('formal_stop_pipe'):
        if preflight or Path(config['formal_stop_pipe']) != archive.parent / 'formal-stop':
            raise ValueError('Formal stop endpoint must remain in this private run scratch')
        os.chdir(archive.parent)
        for name in ('formal-stop.in','formal-stop.out'):os.mkfifo(name,0o600)
        command += ['-chardev', 'pipe,id=formalstop,path=formal-stop',
                    '-device', 'isa-serial,chardev=formalstop,index=1']
    if config.get('chrono_image'):
        command += ['-drive','file='+config['chrono_image']+',if=none,id=chrono,format=raw,readonly=on',
                    '-device','virtio-blk-device,drive=chrono']
    if config.get('formal_capture_limit_bytes') is not None:
        from serial_capture import run_spooled
        return run_spooled(command, archive.parent / 'formal-serial.log',
            capture_limit_bytes=config['formal_capture_limit_bytes'], env=os.environ)
    os.execve(command[0], command, os.environ)


if __name__ == '__main__':
    raise SystemExit(main())
