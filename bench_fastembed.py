
import gc
import time
import onnxruntime as ort
from fastembed import TextEmbedding

MODEL = "BAAI/bge-small-en-v1.5"
TEXTS = ["database index query " * 80] * 128

print("ONNX Runtime:", ort.__version__)
print("Available providers:", ort.get_available_providers())
print("\nStarting benchmark...\n")

for thread_count in (1, 2, 4, 8):
    print(f"Testing {thread_count} threads...")

    model = TextEmbedding(
        model_name=MODEL,
        threads=thread_count,
        providers=["CPUExecutionProvider"]
    )

    # Warm-up: excluded from measurement
    list(model.embed(TEXTS[:8], batch_size=32))

    timings = []

    # Two measured runs
    for run_number in range(2):
        start = time.perf_counter()
        list(model.embed(TEXTS, batch_size=32))
        elapsed = time.perf_counter() - start
        timings.append(elapsed)
        print(f"  Run {run_number + 1}: {elapsed:.2f} seconds")

    average = sum(timings) / len(timings)
    print(f"  Average: {average:.2f} seconds\n")

    del model
    gc.collect()

print("Benchmark completed.")
