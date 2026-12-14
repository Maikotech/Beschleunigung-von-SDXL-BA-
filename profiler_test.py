import torch
from torch.profiler import profile, record_function, ProfilerActivity

torch.profiler.profiler.supported_activities()

with profile(activities=[ProfilerActivity.CPU]) as prof:
    a = "Hello, World!"
    with record_function("my_function"):
        print(a)
print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))
print(prof.key_averages().table(sort_by="GPU_time_total", row_limit=10))
