from pathlib import Path
import csv,hashlib,sys
with Path(__file__).with_name("Sources_R9.csv").open(encoding="utf-8-sig") as f:
    row=next(r for r in csv.DictReader(f) if r["Reference"]=="62")
with Path(sys.argv[1]).open("rb") as fh:
    value=hashlib.file_digest(fh,"sha256").hexdigest()
if value!=row["SHA256"]:
    raise SystemExit("Digest mismatch")
print("OPSD SHA-256 verified",value)
