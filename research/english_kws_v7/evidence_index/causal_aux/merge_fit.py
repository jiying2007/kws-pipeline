"""Preserve original fit receipt, add pre-CHECK control and exact schedule parity."""
import json,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
D=J(P/'fit-receipt.json');C=J(P/'control-fit-receipt.json');assert D['manifest_sha']==C['manifest_sha']and D['protocol_sha']==C['protocol_sha']==sha(P/'protocol.json');assert J(P/'schedule.json')['dual_nominal']==J(P/'control-schedule.json')['energy_only'];assert D['schedule_sha']==sha(P/'schedule.json')and C['schedule_sha']==sha(P/'control-schedule.json')
out=dict(D,arms=dict(D['arms'],**C['arms']),original_fit_sha=sha(P/'fit-receipt.json'),control_fit_sha=sha(P/'control-fit-receipt.json'),control_protocol_sha=sha(P/'control-protocol.json'))
(P/'combined-fit-receipt.json').write_text(json.dumps(out,indent=2)+'\n')
