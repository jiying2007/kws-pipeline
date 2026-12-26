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
    def test_compiled_multistart_and_encoder(self):
        cc=shutil.which('cc')or shutil.which('gcc')
        if cc is None:self.skipTest('C11 compiler unavailable')
        here=Path(__file__).resolve().parent
        suites=[('multistart_query.c','monotone_query_stream.c','test_multistart_query.c'),
                ('causal_conv_gru.c','test_causal_conv_gru.c'),
                ('pcm40_c11.c','test_pcm40_c11.c'),
                ('ctc_readout_c11.c','test_ctc_readout_c11.c'),
                ('window_verifier_c11.c','test_window_verifier_c11.c'),
                ('conditional_state_locator_c11.c','test_conditional_state_locator_c11.c'),
                ('aligned_event_evidence_c11.c','test_aligned_event_evidence_c11.c'),
                ('pcm_query_runtime.c','pcm40_c11.c','multistart_query.c','causal_conv_gru.c','query_match_head_c11.c','test_pcm_query_runtime.c')]
        with tempfile.TemporaryDirectory() as tmp:
            for files in suites:
                out=Path(tmp)/'test'
                subprocess.run([cc,'-std=c11','-O2','-Wall','-Wextra','-Werror',*(str(here/f) for f in files),'-lm','-o',str(out)],check=True,capture_output=True)
                p=subprocess.run([str(out)],check=True,capture_output=True,text=True)
                self.assertIn('PASS',p.stdout)
if __name__=='__main__':unittest.main()
