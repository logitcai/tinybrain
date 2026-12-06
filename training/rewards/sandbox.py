"""Bounded Python execution with Linux Landlock/seccomp or a loopback remote service."""
import argparse
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request


def _run_local(code, timeout, memory_mb, stdin, profile_only=False, tests=''):
    if sys.platform != 'linux':
        raise RuntimeError('Python verification requires Linux Landlock/seccomp or TINYBRAIN_SANDBOX_URL')
    worker = Path(__file__).with_name('sandbox_worker.py')
    sentinel = secrets.token_hex(16) if tests else ''
    payload = dict(code=code, tests=tests, timeout=timeout, memory_mb=memory_mb, profile_only=profile_only, sentinel=sentinel)
    boot_r, boot_w = os.pipe()
    done_r, done_w = os.pipe() if tests else (-1, -1)
    try:
        with tempfile.TemporaryDirectory(prefix='tinybrain-python-') as tmp:
            source = Path(tmp) / 'payload.json'
            source.write_text(json.dumps(payload), encoding='utf-8')
            cmd = [sys.executable, '-I', '-S', '-B', str(worker), str(source), str(boot_w)]
            pass_fds = [boot_w]
            if done_w >= 0:
                cmd.append(str(done_w))
                pass_fds.append(done_w)
            with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
                process = subprocess.Popen(
                    cmd, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr, cwd=tmp, start_new_session=True,
                    env={'PATH': '/usr/bin:/bin', 'PYTHONIOENCODING': 'utf-8', 'OMP_NUM_THREADS': '1'},
                    close_fds=True, pass_fds=tuple(pass_fds))
                os.close(boot_w)
                boot_w = -1
                if done_w >= 0:
                    os.close(done_w)
                    done_w = -1
                try:
                    process.communicate(stdin.encode('utf-8'), timeout=timeout + 2)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        process.kill()
                    process.communicate()
                    return False, 'timeout'
                def output(stream):
                    stream.seek(0)
                    return stream.read(65536).decode('utf-8', errors='replace')
                result, errors = output(stdout), output(stderr)
        boot_err = os.read(boot_r, 4096).decode('utf-8', errors='replace').strip()
        done_token = os.read(done_r, 128).decode('utf-8', errors='replace').strip() if done_r >= 0 else ''
    finally:
        for fd in (boot_r, boot_w, done_r, done_w):
            if fd >= 0:
                os.close(fd)
    if boot_err:
        raise RuntimeError('Python isolation bootstrap failed: ' + boot_err)
    if process.returncode != 0:
        return False, (result + errors)[-4000:]
    if sentinel and done_token != sentinel:
        return False, 'tests did not complete'
    return True, result


def run_python(code: str, timeout: float = 10., memory_mb: int = 1024, stdin: str = '', tests: str = '') -> tuple[bool, str]:
    if not 0 < timeout <= 30 or not 64 <= memory_mb <= 2048:
        raise ValueError('Invalid Python execution resource limit')
    if len(code.encode('utf-8')) > 131072 or len(stdin.encode('utf-8')) > 131072 or len(tests.encode('utf-8')) > 131072:
        return False, 'input limit exceeded'
    remote = os.environ.get('TINYBRAIN_SANDBOX_URL', '').rstrip('/')
    if remote:
        body = dict(code=code, timeout=timeout, memory_mb=memory_mb, stdin=stdin)
        if tests:
            body['tests'] = tests
        request = urllib.request.Request(remote + '/run-python', data=json.dumps(body).encode(),
                                         headers={'Content-Type': 'application/json'})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(request, timeout=timeout + 10) as response:
                result = json.load(response)
        except urllib.error.HTTPError as err:
            try:
                err_body = json.loads(err.read().decode('utf-8', errors='replace'))
            except ValueError:
                err_body = {}
            if isinstance(err_body, dict) and err_body.get('infrastructure_error'):
                raise RuntimeError(err_body['infrastructure_error']) from err
            raise
        if result.get('infrastructure_error'):
            raise RuntimeError(result['infrastructure_error'])
        return bool(result['ok']), str(result['output'])
    return _run_local(code, timeout, memory_mb, stdin, tests=tests)


def _run_local_cases(code, stdins: list[str], timeout: float, memory_mb: int) -> list[tuple[bool, str]]:
    if sys.platform != 'linux':
        raise RuntimeError('Python verification requires Linux Landlock/seccomp or TINYBRAIN_SANDBOX_URL')
    if not stdins:
        return []
    worker = Path(__file__).with_name('sandbox_worker.py')
    sentinel = secrets.token_hex(16)
    payload = dict(code=code, cases=stdins, timeout=timeout, memory_mb=memory_mb, sentinel=sentinel)
    boot_r, boot_w = os.pipe()
    done_r, done_w = os.pipe()
    try:
        with tempfile.TemporaryDirectory(prefix='tinybrain-python-') as tmp:
            source = Path(tmp) / 'payload.json'
            source.write_text(json.dumps(payload), encoding='utf-8')
            cmd = [sys.executable, '-I', '-S', '-B', str(worker), str(source), str(boot_w), str(done_w)]
            with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
                process = subprocess.Popen(
                    cmd, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, cwd=tmp, start_new_session=True,
                    env={'PATH': '/usr/bin:/bin', 'PYTHONIOENCODING': 'utf-8', 'OMP_NUM_THREADS': '1'},
                    close_fds=True, pass_fds=(boot_w, done_w))
                os.close(boot_w)
                boot_w = -1
                os.close(done_w)
                done_w = -1
                try:
                    process.wait(timeout=timeout + 2)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        process.kill()
                    process.wait()
                    return [(False, 'timeout')] * len(stdins)
                stdout.seek(0)
                stderr.seek(0)
                result = stdout.read(262144).decode('utf-8', errors='replace')
                errors = stderr.read(16384).decode('utf-8', errors='replace')
        boot_err = os.read(boot_r, 4096).decode('utf-8', errors='replace').strip()
        done_token = os.read(done_r, 128).decode('utf-8', errors='replace').strip()
    finally:
        for fd in (boot_r, boot_w, done_r, done_w):
            if fd >= 0:
                os.close(fd)
    if boot_err:
        raise RuntimeError('Python isolation bootstrap failed: ' + boot_err)
    if process.returncode != 0 or done_token != sentinel:
        msg = (result + errors)[-4000:] or 'cases did not complete'
        return [(False, msg)] * len(stdins)
    try:
        parsed = json.loads(result)['results']
        return [(bool(r['ok']), str(r['output'])) for r in parsed[:len(stdins)]]
    except (ValueError, KeyError, TypeError):
        return [(False, result[-4000:])] * len(stdins)


def run_python_cases(code: str, stdins: list[str], timeout: float = 10., memory_mb: int = 1024) -> list[tuple[bool, str]]:
    """在单次受限沙箱进程中批量执行同一份代码的多个 stdin 用例。"""
    if not stdins:
        return []
    if not 0 < timeout <= 30 or not 64 <= memory_mb <= 2048:
        raise ValueError('Invalid Python execution resource limit')
    if len(code.encode('utf-8')) > 131072 or sum(len(s.encode('utf-8')) for s in stdins) > 524288:
        return [(False, 'input limit exceeded')] * len(stdins)
    remote = os.environ.get('TINYBRAIN_SANDBOX_URL', '').rstrip('/')
    if remote:
        body = dict(code=code, cases=stdins, timeout=timeout, memory_mb=memory_mb)
        request = urllib.request.Request(remote + '/run-python-cases', data=json.dumps(body).encode(),
                                         headers={'Content-Type': 'application/json'})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(request, timeout=timeout + 10) as response:
                result = json.load(response)
            if result.get('infrastructure_error'):
                raise RuntimeError(result['infrastructure_error'])
            return [(bool(r['ok']), str(r['output'])) for r in result['results']]
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return [run_python(code, timeout=timeout, memory_mb=memory_mb, stdin=s) for s in stdins]
            try:
                err_body = json.loads(err.read().decode('utf-8', errors='replace'))
            except ValueError:
                err_body = {}
            if isinstance(err_body, dict) and err_body.get('infrastructure_error'):
                raise RuntimeError(err_body['infrastructure_error']) from err
            raise
    return _run_local_cases(code, stdins, timeout, memory_mb)


def serve(host='127.0.0.1', port=8081):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    if host != '127.0.0.1':
        raise ValueError('Python verifier service binds only loopback')
    ok, profile = _run_local('', 5, 512, '', profile_only=True)
    if not ok:
        raise RuntimeError('Python isolation bootstrap failed: ' + profile)
    profile = json.loads(profile)
    slots = threading.BoundedSemaphore(4)

    class Handler(BaseHTTPRequestHandler):
        timeout = 30

        def answer(self, status, value):
            body = json.dumps(value).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.answer(200, dict(ready=True, profile=profile)) if self.path == '/health' else self.answer(404, {})

        def do_POST(self):
            if self.path not in ('/run-python', '/run-python-cases'):
                self.answer(404, {})
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
            except ValueError:
                self.answer(400, {})
                return
            if not 0 < length <= 1048576:
                self.answer(413, {})
                return
            try:
                value = json.loads(self.rfile.read(length))
                if not isinstance(value, dict) or not isinstance(value.get('code'), str):
                    raise ValueError('code must be a string')
                code = value['code']
                timeout = float(value.get('timeout', 10))
                memory = int(value.get('memory_mb', 1024))
                if not 0 < timeout <= 30 or not 64 <= memory <= 2048 or len(code.encode()) > 131072:
                    raise ValueError('Invalid resource/input limit')
                if self.path == '/run-python-cases':
                    cases = value.get('cases')
                    if not isinstance(cases, list) or not all(isinstance(s, str) for s in cases) or sum(len(s.encode()) for s in cases) > 524288:
                        raise ValueError('Invalid cases list')
                else:
                    stdin = value.get('stdin', '')
                    tests = value.get('tests', '')
                    if not isinstance(stdin, str) or not isinstance(tests, str) or len(stdin.encode()) > 131072 or len(tests.encode()) > 131072:
                        raise ValueError('Invalid stdin/tests')
            except (ValueError, KeyError, TypeError):
                self.answer(400, {})
                return
            try:
                with slots:
                    if self.path == '/run-python-cases':
                        res = _run_local_cases(code, cases, timeout, memory)
                        self.answer(200, dict(results=[dict(ok=ok, output=out) for ok, out in res]))
                        return
                    ok, output = _run_local(code, timeout, memory, stdin, tests=tests)
                self.answer(200, dict(ok=ok, output=output))
            except Exception as error:
                self.answer(503, dict(infrastructure_error=type(error).__name__))

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    print(json.dumps(dict(ready=True, host=host, port=port, profile=profile)), flush=True)
    server.serve_forever()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--serve',action='store_true');parser.add_argument('--port',type=int,default=8081)
    args=parser.parse_args(argv)
    if args.serve:return serve(port=args.port)
    ok,result=_run_local('',5,512,'',profile_only=True);print(result)
    if not ok:raise SystemExit(1)


if __name__=='__main__':main()
