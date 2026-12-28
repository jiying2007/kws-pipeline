import pathlib,shutil,subprocess,tempfile,unittest,os
class EventPresenceRingTests(unittest.TestCase):
 def test_c11_contract(self):
  cc=os.environ.get('CC','gcc');path=shutil.which(cc)
  if path is None:self.skipTest('C compiler unavailable')
  p=pathlib.Path(__file__).parent
  with tempfile.TemporaryDirectory() as tmp:
   exe=pathlib.Path(tmp)/'test-presence'
   subprocess.run([path,'-O2','-std=c11','-Wall','-Wextra','-Werror',str(p/'event_presence_ring.c'),str(p/'test_event_presence_ring.c'),'-lm','-o',str(exe)],check=True)
   subprocess.run([str(exe)],check=True)
