import psutil
import os


def cpu_usage():
    return psutil.cpu_percent()


def ram_usage():
    p = psutil.Process(os.getpid())
    return p.memory_info().rss / 1024 / 1024