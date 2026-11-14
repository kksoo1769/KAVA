"""One label process per run, serialized JSONL requests and finite deadlines."""
import json
import queue
import subprocess
import threading


class LabelWorker:
    def __init__(self, config):
        self.config = config
        self.process = None
        self.lock = threading.Lock()

    def __call__(self, items):
        with self.lock:
            if self.process is None:
                self.process = subprocess.Popen([self.config.label_python, '-m', 'tools.klava_curation.labels', '--stream'],
                    cwd=self.config.repo_root, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL, text=True, bufsize=1)
                self.responses = queue.Queue()
                process, responses = self.process, self.responses
                def read():
                    for line in process.stdout:
                        responses.put(line)
                    responses.put(None)
                threading.Thread(target=read, daemon=True).start()
            request = {"repo_root": self.config.repo_root, "tokenizer": self.config.tokenizer,
                       "max_len": self.config.max_len, "vision_tokens": self.config.vision_tokens, "items": items}
            try:
                self.process.stdin.write(json.dumps(request, ensure_ascii=False) + '\n')
                self.process.stdin.flush()
                line = self.responses.get(timeout=120)
                if line is None:
                    raise RuntimeError('label_worker_exited')
                return json.loads(line)
            except Exception:
                self.close()
                raise

    def close(self):
        if self.process is not None:
            process, self.process = self.process, None
            process.kill()
            process.wait(timeout=5)
            process.stdin.close()
            process.stdout.close()
