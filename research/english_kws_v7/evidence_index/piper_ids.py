"""Exact native codepoint phoneme IDs with mandatory stress and pads."""
def ids_for(symbols,stress,inv):
    if len(symbols)!=len(stress):raise ValueError('stress mismatch')
    chars=[]
    for x,st in zip(symbols,stress):
        if x in ('<bos>','<eos>'):continue
        if x=='<sp>':chars.append(' ');continue
        if st==1:chars.append('ˈ')
        elif st==2:chars.append('ˌ')
        chars.extend(x)
    chars.append('.');ids=list(inv['^'])
    for x in chars:
        if x not in inv:raise ValueError('missing native phone '+x)
        ids.extend(inv[x]);ids.extend(inv['_'])
    ids.extend(inv['$']);return chars,ids
