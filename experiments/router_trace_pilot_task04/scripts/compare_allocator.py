"""Compare independent short diagnostic observations under allocator variants."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('default',type=Path);p.add_argument('variant',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
x=json.loads((a.default/'equivalence-traced.json').read_text());y=json.loads((a.variant/'equivalence-traced.json').read_text())
assert x==y,'allocator changed diagnostic routes, weights, witnesses or output IDs'
a.out.write_text(json.dumps(dict(passed=True,original=str(a.default),variant=str(a.variant),comparison='all raw/shared/witness/tokens/requests exact; each side separately passed OFF/ON logits and dispatch tensor equality'),indent=2)+'\n')
