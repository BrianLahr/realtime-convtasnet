import threading
import queue
import time


class InferenceWorker:
    def __init__(self, separator):
        self.separator = separator
        self.in_q = queue.Queue(maxsize=4)
        self.out_q = queue.Queue(maxsize=4)
        self.running = True

        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self):
        while self.running:
            try:
                chunk = self.in_q.get(timeout=0.1)

                t0 = time.time()
                s1, s2 = self.separator.process(chunk)
                dt = time.time() - t0

                self.out_q.put((s1, s2, dt))

            except:
                pass

    def stop(self):
        self.running = False