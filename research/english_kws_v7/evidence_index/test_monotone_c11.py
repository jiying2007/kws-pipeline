import shutil,subprocess,tempfile,unittest
from pathlib import Path
class TestMonotoneC11(unittest.TestCase):
    def test_compiled_contract(self):
        cc=shutil.which('cc')or shutil.which('gcc')
        if cc is None:self.skipTest('C11 compiler unavailable')
        here=Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory()as tmp:
            out=Path(tmp)/'test'
            subprocess.run([cc,'-std=c11','-O2','-Wall','-Wextra','-Werror',str(here/'monotone_query_stream.c'),str(here/'test_monotone_query_stream.c'),'-lm','-o',str(out)],check=True,capture_output=True)
            p=subprocess.run([str(out)],check=True,capture_output=True,text=True)
            self.assertIn('PASS',p.stdout)
    def test_compiled_query_head(self):
        cc=shutil.which('cc')or shutil.which('gcc')
        if cc is None:self.skipTest('C11 compiler unavailable')
        here=Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory()as tmp:
            out=Path(tmp)/'test'
            subprocess.run([cc,'-std=c11','-O2','-Wall','-Wextra','-Werror',str(here/'query_match_head_c11.c'),str(here/'test_query_match_head_c11.c'),'-lm','-o',str(out)],check=True,capture_output=True)
            p=subprocess.run([str(out)],check=True,capture_output=True,text=True)
            self.assertIn('PASS',p.stdout)
if __name__=='__main__':unittest.main()
