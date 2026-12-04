"""Generate Harness-owned experiment timing without editing accepted fixtures."""


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError('Accepted timing attachment point changed')
    return source.replace(before, after, 1)


def controller_checks(source):
    begin = source.index("    limits = plan['limits']\n")
    end = source.index('\n\ndef require_review', begin)
    validation = '''    limits = plan['limits']
    if limits.get('timer_owner') != 'harness':
        raise RuntimeError('A null experiment budget requires trusted Harness timing')
    for key in ('model_seconds', 'outer_wall_seconds', 'ssh_observation_seconds'):
        if limits.get(key, 'missing') is not None:
            raise RuntimeError('Harness experiments cannot have a sandbox experiment timer')
    for key in ('public_boot_preflight_seconds', 'startup_seconds', 'handoff_seconds', 'cleanup_export_seconds'):
        if type(limits.get(key)) is not int or limits[key] <= 0:
            raise RuntimeError('Boot, account handoff and cleanup remain bounded')
'''
    source = source[:begin] + validation + source[end:]
    source = replace_once(source,
        "    required = limits['outer_wall_seconds'] + limits['refresh_avoidance_margin_seconds']",
        "    required = sum(limits[key] for key in ('public_boot_preflight_seconds', 'startup_seconds', 'handoff_seconds', 'refresh_avoidance_margin_seconds'))")
    source = replace_once(source, 'Normal account does not cover this bounded no-refresh run',
        'Normal account does not cover the bounded bootstrap; refresh is not forced')
    source = replace_once(source,
        "'refresh_requested': False, 'original_document_changed': False}",
        "'refresh_requested': False, 'original_document_changed': False,\n"
        "            'validity_scope': 'bootstrap_only', 'experiment_duration_covered': False}")
    return source


def guardian(source):
    source = replace_once(source,
        '    if expiry.get("required_remaining_seconds", 0) < sum(plan["limits"][name] for name in (\n'
        '            "outer_wall_seconds", "refresh_avoidance_margin_seconds")):',
        '    if (expiry.get("validity_scope") != "bootstrap_only" or expiry.get("experiment_duration_covered") is not False\n'
        '            or expiry.get("required_remaining_seconds", 0) < sum(plan["limits"][name] for name in (\n'
        '                "public_boot_preflight_seconds", "startup_seconds", "handoff_seconds", "refresh_avoidance_margin_seconds"))):')
    source = replace_once(source, "Trusted controller's no-refresh expiry check is incomplete",
        "Trusted controller's bounded bootstrap expiry check is incomplete")
    source = replace_once(source,
        '                if time.monotonic() >= deadline:',
        '                if process.poll() is not None and deadline is None:\n'
        '                    deadline = time.monotonic() + plan["limits"]["cleanup_export_seconds"]\n'
        '                if deadline is not None and time.monotonic() >= deadline:')
    source = replace_once(source, 'Bounded startup or author phase expired',
        'Bounded startup, handoff or post-client cleanup expired')
    source = replace_once(source,
        '                            deadline = time.monotonic() + plan["limits"]["model_seconds"]',
        '                            deadline = None  # Experiment timing belongs to the trusted Harness.')
    source = replace_once(source,
        "    except Exception as exc:\n        summary.update(status='cancelled' if cancelled else 'failed', error_type=type(exc).__name__)",
        "    except Exception as exc:\n"
        "        if isinstance(exc, TimeoutError):\n"
        "            summary['timeout_scope'] = 'cleanup' if summary['prompt_eof_released'] else 'startup'\n"
        "        summary.update(status='cancelled' if cancelled else 'failed', error_type=type(exc).__name__)")
    return source


def phase_evidence(source):
    source = replace_once(source,
        "        result.update(author_status='completed' if finished else 'timed_out' if summary.get('error_type') == 'TimeoutError' else 'failed',",
        "        result.update(author_status='completed' if finished else 'lifecycle_timeout' if summary.get('error_type') == 'TimeoutError' else 'failed',\n"
        "                      timer_owner='harness', experiment_timeout_assigned=False, timeout_scope=summary.get('timeout_scope'),")
    return source


def guest_init(source, cleanup_seconds):
    begin = source.index('# PID1 retains the final cleanup obligation')
    end = source.rindex('\nfinish\n')
    finalization = source[begin:end]
    wrapped = ("cat > /finalize-phase.sh <<'FINALIZE_PHASE'\n#!/bin/sh\n"
        'component_exit=$1\npreflight_exit=$2\npreflight_cleanup_exit=$3\nguardian_exit=$4\n'
        + finalization + '\nFINALIZE_PHASE\n'
        '/bin/busybox timeout -s TERM -k 3 ' + str(cleanup_seconds)
        + ' /bin/busybox sh /finalize-phase.sh "$component_exit" "$preflight_exit" "$preflight_cleanup_exit" "$guardian_exit"\n'
        'finalization_exit=$?\n'
        "printf 'CURSOR_FINALIZATION_EXIT=%s\\n' \"$finalization_exit\"\n")
    return source[:begin] + wrapped + source[end:]
