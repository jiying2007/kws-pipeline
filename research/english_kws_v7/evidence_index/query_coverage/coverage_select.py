"""Freeze positive-query coverage before audio generation.
CMUDict stress-stripped unique pronunciation, one-phone minimal pairs, no target names.
Greedy coverage per estimated phone-count render cost; held strata separate bigram/trigram novelty."""
from pathlib import Path
import collections,hashlib,json,re,sys
import cmudict,wordfreq
P=Path(__file__).resolve().parent;R=P.parent
PHONES=set('AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH'.split())
# Whole previous V1348 inspected body inventory (retained pre-reset audit listing) plus V1348 itself.
OLD=set("""again alive arrive author back backed bag bags bail bake baked bale bales bane banish battle beam beams bed behave believe bell bench bend bender bent berry best bet bib bike bikes bill binder bird birth blend blended bloom blooms boat bolt book bowl brick brush brushes bum bump bus buses buzz buzzes cab can cane canes cap cape chalk cheat chill chilled chin choice choke cinder clap clapped clean cleaned clearly climb climbed clip clips cloud coat coin cook corn cup cups daily dawn deem deep dental dented desk dime dimes dote down downs drape drapes drive drone drum drums dry duck dutch eye face faced fade faded faint fair fame father feast feel fin fine five flag flip flipped float floats foam foams fold folded gabble gain gains game gape gavel gin glove glow glows goat grab grabbed great grey grin grinned gush hair hate heap heat heel height hide high hill hinder hint hiss hisses hive hook hose hum hummed hunt hunted inside jam jams join joke judge jump keep kick kicked king kings lamb lamp late leaf league leak leap lease leash lentil less light load loaded look looked lush mace main map maps mash mat mats may me mead meal meant medal mended mental mess method mill minder mint mission mitten mix mixes mode mole mood most mug mum mush need needed night note now offer once ought over pack packed paint pale pales pass path peel peeled phase phased pike pikes pill pinned plate play please plow plows pond price pull pulled pump push pushes rabble race rain ram rash rather rattle rave ravel ray read red reed reef reel rent rental repeat rest rib rice ride rinse rinses rise road roast robe room rope rose rub rubbed rude rug rum rush sail sailed say scentented scoot scooted scratch scratches seal seat sender sewn sheet side sight sing sings sinned skate skated slowly snail sniff sniffs soon spoon sue suit sweep sweeps swing swings talk tame tank tap taps taught tease teeth tell tended tender thank thanks that the thick thief thin thrice thrive throne thumb thump tick tide tie time times today tomorrow town towns try tuck twist twisted vane vanish veil vend vendor vent verb verse very vest vet vine vision voice volt vote walk walked want wanted wash washes wave well wink winked wipe wiped wish wishes word work worse worth would wrap wrapped wreath yawn yeast you zeal zero zest zone zoo zoom zoot dame scented hay""".split())
# Ensure no exact target spellings or offensive/common taboo words from automatic lexical pool.
OLD|=set('hey mero vosen homero assholes asshole fuck fucking fucked shit bitch cunt tits dick cock piss rape raped rapes racist nigger nigga faggot fag slut whore sex sexy porn nude naked'.split())
J=lambda p:json.loads(p.read_text());norm=lambda q:tuple(p.rstrip('012')for p in q)
def grams(q,n):return {q[i:i+n]for i in range(len(q)-n+1)}
def coverage(pairs,n):return set().union(*(grams(norm(q),n)for p in pairs for q in p['phones'])) if pairs else set()
def key(p):return tuple(p['words'])
def main():
 d=J(R/'v1348_owned_body/manifest.json')
 for f in d['families'].values():OLD.update(w for r in f for w in r[:2])
 for f in R.glob('v13*/*renders.json'):
  for r in J(f).get('rows',[]):
   if isinstance(r.get('body'),str):OLD.add(r['body'])
   OLD.update(x for x in r.get('words',[])if isinstance(x,str))
 D=cmudict.dict();hom=collections.defaultdict(set)
 for w,qs in D.items():
  for q in qs:hom[norm(q)].add(w)
 words={};freq={}
 for w,qs in D.items():
  if w in OLD or not re.fullmatch('[a-z]{3,13}',w)or len(qs)!=1 or not 3<=len(qs[0])<=8:continue
  q=tuple(qs[0]);n=norm(q)
  if len(hom[n])!=1 or not set(n)<=PHONES:continue
  z=wordfreq.zipf_frequency(w,'en')
  if z>=3.3:words[w]=q;freq[w]=z
 buckets=collections.defaultdict(list)
 for w,q in words.items():
  q=norm(q)
  for i in range(len(q)):buckets[q[:i]+('*',)+q[i+1:]].append(w)
 keys=set()
 for v in buckets.values():
  for i,a in enumerate(v):
   for b in v[i+1:]:
    if norm(words[a])!=norm(words[b]):keys.add(tuple(sorted((a,b))))
 pool=[]
 for a,b in sorted(keys):
  p,q=words[a],words[b];n,m=norm(p),norm(q);diff=[i for i,(x,y)in enumerate(zip(n,m))if x!=y]
  if len(diff)!=1:raise ValueError('pair')
  pool.append(dict(words=[a,b],phones=[list(p),list(q)],position=diff[0],freq=min(freq[a],freq[b]),estimated_seconds=round(.55+.09*(len(p)+len(q)),3)))
 print('pool',len(pool),'words',len(words),flush=True)
 # All 39 positive query phones must receive occurrences, aim >=4; then cover both bigrams and internal trigrams.
 counts=collections.Counter();covered=[set(),set(),set()];used=set();train=[]
 cache={key(p):[grams(norm(p['phones'][0]),n)|grams(norm(p['phones'][1]),n)for n in (1,2,3)]for p in pool}
 for step in range(144):
  def score(p):
   g=cache[key(p)];rare=sum(max(0,4-counts[x[0]]) for x in g[0]);nov=[len(g[i]-covered[i])for i in range(3)]
   return (35*nov[0]+5*rare+2.2*nov[1]+.7*nov[2]+.15*p['freq'])/p['estimated_seconds']
  eligible=[p for p in pool if not used.intersection(p['words'])]
  p=max(eligible,key=lambda p:(score(p),p['freq'],tuple(p['words'])))
  used.update(p['words']);train.append(p)
  for q in p['phones']:counts.update(norm(q))
  for i,g in enumerate(cache[key(p)]):covered[i]|=g
 if set(counts)!=PHONES or min(counts.values())<2:raise ValueError(('coverage',set(PHONES)-set(counts),min(counts.values())))
 remaining=[]
 for p in pool:
  if used.intersection(p['words'])or len(p['phones'][0])<4:continue
  gs=[cache[key(p)][i] for i in range(3)]
  if not gs[0]<=covered[0]or not gs[1]<=covered[1]:continue
  q=[norm(x)for x in p['phones']]
  all_known=gs[2]<=covered[2]
  both_novel=all(grams(x,3)-covered[2]for x in q)
  if all_known:remaining.append(dict(p,stratum='covered_trigram'))
  elif both_novel:remaining.append(dict(p,stratum='novel_trigram'))
 print('strata',collections.Counter(x['stratum']for x in remaining),flush=True)
 held={}
 # To ensure both panels contain each stratum and contrast positions, choose one position class per stratum/intent.
 for s in ('CAL','LOCKED'):
  rows=[]
  for st in ('covered_trigram','novel_trigram'):
   for pos in ('onset','medial','final'):
    for intent in (True,False):
     opts=[p for p in remaining if p['stratum']==st and not used.intersection(p['words']) and ('onset'if p['position']==0 else 'final' if p['position']==len(p['phones'][0])-1 else 'medial')==pos]
     if not opts:raise ValueError(('insufficient',s,st,pos,intent))
     p=max(opts,key=lambda p:(p['freq'],-p['estimated_seconds'],tuple(p['words'])));used.update(p['words']);rows.append(dict(p,intent=intent,position_class=pos))
  held[s]=rows
 out=dict(scope='Pre-render query coverage; dictionary pronunciations not acoustic truth; cost is estimated not measured; TRAIN queries only.',cmudict=cmudict.__version__,wordfreq=__import__('importlib.metadata').metadata.version('wordfreq'),dictionary_sha=hashlib.sha256(cmudict.dict_string().encode()).hexdigest(),previous_body_count=len(OLD),train=train,held=held,train_counts=dict(sorted(counts.items())),train_grams={str(n):len(covered[n-1])for n in (1,2,3)},pool_pairs=len(pool),available_strata=dict(collections.Counter(x['stratum']for x in remaining)))
 (P/'selection.json').write_text(json.dumps(out,indent=2)+'\n')
 print('coverage',len(counts),min(counts.values()),out['train_grams'],flush=True);print('held',[(s,[(p['words'],p['stratum'],p['position_class'],p['intent'])for p in a])for s,a in held.items()],flush=True)
if __name__=='__main__':main()
