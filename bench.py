import time
from fastembed import TextEmbedding
t = ["database index query " * 80] * 32
for th in (None, 2, 4, 8):
    m = TextEmbedding("BAAI/bge-small-en-v1.5", threads=th)
    s = time.time(); list(m.embed(t, batch_size=32))
    print("threads", th, round(time.time() - s, 1), "s for 32 chunks")