"""Executed only inside the established outer NsJail after the trusted launch barrier."""
import ctypes
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit


def main():
    libc = ctypes.CDLL(None, use_errno=True)
    class Header(ctypes.Structure):
        _fields_ = [('version', ctypes.c_uint32), ('pid', ctypes.c_int)]
    class Data(ctypes.Structure):
        _fields_ = [('effective', ctypes.c_uint32), ('permitted', ctypes.c_uint32), ('inheritable', ctypes.c_uint32)]
    header = Header(0x20080522, 0)
    caps = (Data * 2)()
    if libc.capget(ctypes.byref(header), ctypes.byref(caps)) != 0:
        raise RuntimeError('Capability metadata unavailable')
    guard = {'no_new_privs': libc.prctl(39, 0, 0, 0, 0), 'seccomp': libc.prctl(21, 0, 0, 0, 0),
             'capabilities_zero': all(getattr(x, k) == 0 for x in caps for k in ('effective', 'permitted', 'inheritable')),
             'outer_proc_absent': not Path('/proc/self').exists()}
    print('OUTER_RUNTIME_GUARD=' + json.dumps(guard), flush=True)
    if guard != {'no_new_privs': 1, 'seccomp': 2, 'capabilities_zero': True, 'outer_proc_absent': True}:
        raise RuntimeError('Existing outer runtime guard failed')
    sys.path.insert(0, '/fixture')
    from build_initramfs import build_initramfs
    mapping = json.loads(Path('/fixture/mapping.json').read_text())
    extras = {key: Path('/fixture') / value for key, value in mapping.items()}
    proxy = urlsplit(os.environ['HTTPS_PROXY'])
    if proxy.hostname != '127.0.0.1' or proxy.port != 3128:
        raise RuntimeError('Unexpected approved opaque proxy')
    auth = proxy.netloc.rsplit('@', 1)[0] + '@' if '@' in proxy.netloc else ''
    extras['/net/proxy-url'] = proxy._replace(netloc=auth + '10.0.2.100:3128').geturl().encode()
    login = sys.stdin.buffer.read(524289)
    if not 0 < len(login) <= 524288 or not isinstance(json.loads(login), dict):
        raise RuntimeError('Invalid single temporary normal account document')
    extras['/runtime-login/auth.json'] = login
    os.umask(0o077)
    build_initramfs('/work/cursor-account.cpio.gz', '/qemu/bin/busybox.static', extras)
    del login, extras
    net = 'user,id=net0,ipv4=on,ipv6=off,restrict=on,guestfwd=tcp:10.0.2.100:3128-cmd:/usr/bin/env LD_LIBRARY_PATH=/__sandbox/relay-lib /__sandbox/bin/socat STDIO TCP4:127.0.0.1:3128'
    command = ['/qemu/lib/ld-musl-x86_64.so.1', '--library-path', '/qemu/lib:/qemu/usr/lib',
               '/qemu/usr/bin/qemu-system-x86_64', '-machine', 'microvm', '-accel', 'tcg,thread=multi',
               '-cpu', 'max', '-m', '4096', '-smp', '2', '-nodefaults', '-display', 'none', '-monitor', 'none',
               '-serial', 'stdio', '-no-reboot', '-L', '/qemu/usr/share/qemu', '-bios', '/qemu/usr/share/qemu/bios-microvm.bin',
               '-kernel', '/qemu/boot/vmlinuz-virt', '-initrd', '/work/cursor-account.cpio.gz',
               '-netdev', net, '-device', 'virtio-net-device,netdev=net0',
               '-append', 'console=ttyS0 rdinit=/init panic=1 quiet']
    for image in ('cursor', 'cad'):
        command += ['-drive', f'file=/runtime/{image}.squashfs,if=none,id={image},format=raw,readonly=on',
                    '-device', f'virtio-blk-device,drive={image}']
    os.environ['QEMU_MODULE_DIR'] = '/qemu/usr/lib/qemu'
    os.execve(command[0], command, os.environ)


if __name__ == '__main__':
    main()
