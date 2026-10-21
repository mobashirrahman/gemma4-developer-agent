"""pytest plugin used by synth_tasks.py: per-test outcomes, short failure messages, optional function coverage
(sys.monitoring PY_START), and a SIGALRM per-test timeout. Output: JSON at $SYNTH_OUT."""
import json
import os
import signal
import sys

OUT = os.environ['SYNTH_OUT']
COV = os.environ.get('SYNTH_COV') == '1'
ROOTS = [r for r in os.environ.get('SYNTH_SRC', '').split(os.pathsep) if r]
TMO = int(os.environ.get('SYNTH_TIMEOUT', '15'))
res, cov, cur = {}, {}, [None]
canon = {}


def pytest_configure(config):
    if not COV:
        return
    mon = sys.monitoring
    mon.use_tool_id(3, 'synth')

    def cb(code, off):
        fn = code.co_filename
        if not any(fn.startswith(r) for r in ROOTS):
            return mon.DISABLE
        t = cur[0]
        if t is not None:
            cov.setdefault(t, set()).add((fn, code.co_qualname))
    mon.register_callback(3, mon.events.PY_START, cb)
    mon.set_events(3, mon.events.PY_START)


def pytest_runtest_protocol(item, nextitem):
    cid = os.path.relpath(str(item.fspath), os.getcwd()) + '::' + item.nodeid.split('::', 1)[-1] if '::' in item.nodeid else item.nodeid
    canon[item.nodeid] = cid
    cur[0] = cid
    return None


def pytest_runtest_call(item):
    def h(*a):
        raise TimeoutError(f'synth per-test timeout {TMO}s')
    try:
        signal.signal(signal.SIGALRM, h)
        signal.alarm(TMO)
    except Exception:
        pass


def pytest_runtest_logreport(report):
    signal.alarm(0)
    d = res.setdefault(canon.get(report.nodeid, report.nodeid), {'outcome': 'passed', 'msg': '', 'phase': ''})
    if report.failed:
        if d['outcome'] == 'passed' or report.when == 'call':
            msg = ''
            try:
                msg = report.longrepr.reprcrash.message
            except Exception:
                msg = str(report.longrepr)[-300:]
            d.update(outcome='failed' if report.when == 'call' else 'error', msg=msg[:600], phase=report.when)
            if 'synth per-test timeout' in msg:
                d['outcome'] = 'timeout'
    elif report.skipped and d['outcome'] == 'passed':
        d['outcome'] = 'skipped'


def pytest_sessionfinish(session, exitstatus):
    base = os.path.join(os.environ['SYNTH_OUT'])
    json.dump({'results': res, 'cov': {k: sorted(v) for k, v in cov.items()}}, open(base, 'w'))
