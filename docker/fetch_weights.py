"""Download models.zip of release 1.0, check it and unpack it: fetch_weights.py <target dir>."""
import hashlib
import io
import sys
import zipfile
from urllib.request import urlopen

URL = "https://github.com/ivipsourcecode/RaP-Net/releases/download/1.0/models.zip"
SHA256 = "f0ddf99fcd8e9c208ec8c4c2f62110609990d281790672f74541d17550ae157a"

with urlopen(URL, timeout=300) as reply:
    data = reply.read()
if hashlib.sha256(data).hexdigest() != SHA256:
    sys.exit("models.zip: wrong checksum")
with zipfile.ZipFile(io.BytesIO(data)) as archive:
    archive.extractall(sys.argv[1])
    print("unpacked", archive.namelist())
