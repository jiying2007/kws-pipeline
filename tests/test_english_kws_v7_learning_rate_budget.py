"""Temporary-ledger W4 allocation tests. No real ledger, protocol or NN use."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import threading
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.english_kws_v7.learning_rate import budget as b

PROTOCOL_SHA = '1' * 64
CORPUS_SHA = '2' * 64


def pin(path):
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': b.sha(path)}


def write_json(path, value):
    path.write_bytes(b.canonical(value))
    return pin(path)


class TemporaryLedger:
    def __init__(self, root, historical_fits=0, historical_updates=0):
        self.root = root
        self.ledger = root / 'ledger'
        self.ledger.mkdir()
        self.audit_path = root / 'original-audit.json'
        self.audit = {'schema': 'kws-dualwakeword-global-budget-audit-v1',
                      'ledger_absolute_path': str(self.ledger), 'global_max_fits': 16,
                      'global_max_updates': 32768, 'historical_target_fits': historical_fits,
                      'historical_target_updates': historical_updates}
        self.audit_pin = write_json(self.audit_path, self.audit)
        prior = []
        for arm_index, (arm, seeds) in enumerate(b.PRIOR_SEEDS.items()):
            for candidate_index, (candidate, seed) in enumerate(seeds.items()):
                previous = 2 * arm_index + candidate_index
                value = {'arm': arm, 'candidate': candidate, 'seed': seed, 'seed_index': 0,
                         'training_protocol_sha256': str(3 + arm_index) * 64,
                         'corpus_sha256': ('6' if arm_index == 0 else '7') * 64,
                         'updates_reserved': 2048, 'global_budget_audit_sha256': self.audit_pin['sha256'],
                         'output': str(root / f'old-{arm_index}-{candidate}'),
                         'previous_global_fits': historical_fits + previous,
                         'previous_global_reserved_updates': historical_updates + previous * 2048}
                if arm_index in (1, 2):
                    value.update(schema=b.PRIOR_CANONICAL_SCHEMAS[arm], automatic_retries=0,
                                 failure_releases_reservation=False, budget_baseline_sha256='7' * 64)
                    name = hashlib.sha256(b.canonical(value)).hexdigest()
                else:
                    name = hashlib.sha256(f'historical-filename-{candidate}'.encode()).hexdigest()
                prior.append(write_json(self.ledger / ('fit-' + name + '.json'), value))
        claims = []
        for candidate in b.SEEDS:
            claims.append(write_json(self.ledger / f'holdout-{candidate}.json', {
                'schema': 'kws-weak-holdout-once-v2', 'arm': 'W1R-short-input-native-pcm-v2',
                'candidate': candidate, 'retry_allowed': False,
                'scope': 'temporary metadata only, no payload path'}))
        self.baseline_path = root / 'new-baseline.json'
        self.baseline = {'schema': b.BASELINE_SCHEMA, 'global_ledger': str(self.ledger),
                         'global_budget_audit': self.audit_pin, 'prior_fit_records': prior,
                         'prior_fits': 6, 'prior_reserved_updates': 12288,
                         'preserved_non_fit_records': claims}
        baseline_pin = write_json(self.baseline_path, self.baseline)
        self.protocol = {'arm': b.ARM, 'global_ledger': str(self.ledger),
                         'global_budget_audit': self.audit_pin, 'budget_baseline': baseline_pin,
                         'train_dataset': {'sha256': CORPUS_SHA},
                         'training': {'seeds': dict(b.SEEDS), 'updates_per_fit': 2048, 'max_fits': 2},
                         'output_directories': {candidate: str(root / 'new-models' / candidate.lower()) for candidate in b.SEEDS}}

    def repin_baseline(self):
        self.protocol['budget_baseline'] = write_json(self.baseline_path, self.baseline)

    def redeclare_prior(self, index, value, content_name=True, suffix=b''):
        """Only test fixtures may re-pin deliberately invalid prior metadata."""
        old_path = Path(self.baseline['prior_fit_records'][index]['path'])
        raw = b.canonical(value) + suffix
        path = (self.ledger / ('fit-' + hashlib.sha256(raw).hexdigest() + '.json')
                if content_name else old_path)
        path.write_bytes(raw)
        if old_path != path:
            old_path.unlink()
        self.baseline['prior_fit_records'][index] = pin(path)
        self.repin_baseline()

    def reserve(self, candidate='MERO', protocol_sha=PROTOCOL_SHA, corpus_sha=CORPUS_SHA):
        return b.reserve_fit(self.protocol, protocol_sha, corpus_sha, candidate,
                             self.protocol['output_directories'][candidate])

    def new_records(self):
        return {p.name: json.loads(p.read_bytes()) for p in self.ledger.glob('fit-*.json')
                if json.loads(p.read_bytes()).get('arm') == b.ARM}


class LearningRateBudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='w4-budget-fixture-')
        self.root = Path(self.temp.name)
        self.fixture = TemporaryLedger(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def assert_no_new(self):
        self.assertEqual(self.fixture.new_records(), {})
        self.assertFalse((self.fixture.ledger / '.allocation-lock').exists())

    def test_readonly_six_prior_baseline_and_legacy_names(self):
        before = {p.name: p.read_bytes() for p in self.fixture.ledger.iterdir()}
        ledger, audit, prior = b.validate_baseline(self.fixture.protocol)
        self.assertEqual(ledger, self.fixture.ledger)
        self.assertEqual(len(prior), 6)
        self.assertEqual(sum(x['updates_reserved'] for x in prior.values()), 12288)
        self.assertEqual({p.name: p.read_bytes() for p in ledger.iterdir()}, before)
        self.assertTrue(any(item['sha256'] not in Path(item['path']).name
                            for item in self.fixture.baseline['prior_fit_records'][:2]))
        self.assertEqual(audit['global_max_updates'], 32768)

    def test_two_new_candidates_can_reuse_w2_w3_seeds_only_under_new_arm(self):
        prior = {p.name: p.read_bytes() for p in self.fixture.ledger.iterdir()}
        first = self.fixture.reserve('MERO')
        second = self.fixture.reserve('VOSEN')
        for index, (record, path, digest) in enumerate((first, second)):
            self.assertEqual(record['schema'], b.RESERVATION_SCHEMA)
            self.assertEqual(record['arm'], 'W4-frame-ctc-lr10-native-request-v1')
            self.assertEqual(record['seed'], (76001, 76002)[index])
            self.assertEqual(record['previous_global_fits'], 6 + index)
            self.assertEqual(record['previous_global_reserved_updates'], 12288 + index * 2048)
            self.assertEqual(Path(path).read_bytes(), b.canonical(record))
            self.assertEqual(Path(path).name, 'fit-' + digest + '.json')
            self.assertEqual(b.sha(path), digest)
            self.assertEqual(stat.S_IMODE(Path(path).stat().st_mode), 0o600)
        self.assertEqual(len(list(self.fixture.ledger.glob('fit-*.json'))), 8)
        self.assertEqual(sum(x['updates_reserved'] for x in self.fixture.new_records().values()), 4096)
        self.assertTrue(all((self.fixture.ledger / name).read_bytes() == raw for name, raw in prior.items()))
        with self.assertRaisesRegex(ValueError, 'BUDGET_EXHAUSTED'):
            self.fixture.reserve('MERO')

    def test_same_candidate_once_and_failure_not_refunded(self):
        self.fixture.reserve('MERO')
        output = Path(self.fixture.protocol['output_directories']['MERO'])
        output.mkdir(parents=True)
        write_json(output / 'FAILED.json', {'fixture_only': True, 'fit_failed': True})
        with self.assertRaisesRegex(ValueError, 'FIT_ALREADY_RESERVED_NO_RETRY'):
            self.fixture.reserve('MERO')
        self.assertEqual(len(self.fixture.new_records()), 1)

    def test_all_baseline_pins_are_rechecked_under_allocation_lock(self):
        seen = []
        original = b.pinned
        def under_lock(item):
            self.assertTrue((self.fixture.ledger / '.allocation-lock').is_dir())
            seen.append(item['path'])
            return original(item)
        with mock.patch.object(b, 'pinned', side_effect=under_lock):
            self.fixture.reserve()
        required = [self.fixture.audit_pin, self.fixture.protocol['budget_baseline']]
        required += self.fixture.baseline['prior_fit_records'] + self.fixture.baseline['preserved_non_fit_records']
        self.assertTrue({x['path'] for x in required} <= set(seen))

    def test_file_and_directory_are_fsynced(self):
        kinds = []
        original = os.fsync
        def sync(fd):
            mode = os.fstat(fd).st_mode
            kinds.append('directory' if stat.S_ISDIR(mode) else 'file')
            return original(fd)
        with mock.patch.object(b.os, 'fsync', side_effect=sync):
            self.fixture.reserve()
        self.assertEqual(kinds, ['file', 'directory'])

    def test_fsync_failure_leaves_consumed_reservation(self):
        with mock.patch.object(b.os, 'fsync', side_effect=OSError('simulated disk sync failure')):
            with self.assertRaises(OSError):
                self.fixture.reserve()
        self.assertEqual(len(self.fixture.new_records()), 1)
        self.assertFalse((self.fixture.ledger / '.allocation-lock').exists())
        with self.assertRaisesRegex(ValueError, 'FIT_ALREADY_RESERVED_NO_RETRY'):
            self.fixture.reserve()

    def test_prior_fit_tampering_is_rejected(self):
        path = Path(self.fixture.baseline['prior_fit_records'][0]['path'])
        value = json.loads(path.read_bytes()); value['updates_reserved'] = 1
        path.write_bytes(b.canonical(value))
        with self.assertRaisesRegex(ValueError, 'PIN_CHANGED'):
            self.fixture.reserve()
        self.assert_no_new()

    def test_prior_fit_removal_is_rejected(self):
        Path(self.fixture.baseline['prior_fit_records'][2]['path']).unlink()
        with self.assertRaisesRegex(ValueError, 'REGULAR_ABSOLUTE_PIN'):
            self.fixture.reserve()
        self.assert_no_new()

    def test_old_holdout_claim_tampering_is_rejected_without_payload_access(self):
        path = Path(self.fixture.baseline['preserved_non_fit_records'][0]['path'])
        value = json.loads(path.read_bytes()); value['retry_allowed'] = True
        path.write_bytes(b.canonical(value))
        with self.assertRaisesRegex(ValueError, 'PIN_CHANGED'):
            self.fixture.reserve()
        self.assert_no_new()

    def test_missing_or_duplicate_prior_pairs_cannot_be_redeclared(self):
        self.fixture.baseline['prior_fit_records'][3] = self.fixture.baseline['prior_fit_records'][2]
        self.fixture.repin_baseline()
        with self.assertRaisesRegex(ValueError, 'DISTINCT_ORIGINAL_FIT_PATH'):
            self.fixture.reserve()
        self.assert_no_new()

    def test_changed_baseline_totals_cannot_be_redeclared(self):
        self.fixture.baseline['prior_reserved_updates'] = 4096
        self.fixture.repin_baseline()
        with self.assertRaisesRegex(ValueError, 'SIX_PRIOR_FITS_AND_12288'):
            self.fixture.reserve()
        self.assert_no_new()

    def test_four_prior_fits_do_not_allow_w4_before_both_w3_reservations(self):
        self.fixture.baseline['prior_fit_records'] = self.fixture.baseline['prior_fit_records'][:4]
        self.fixture.baseline['prior_fits'] = 4
        self.fixture.baseline['prior_reserved_updates'] = 8192
        self.fixture.repin_baseline()
        with self.assertRaisesRegex(ValueError, 'EXACT_SIX_PRIOR_FIT_PINS'):
            self.fixture.reserve()
        self.assert_no_new()

    def test_w3_record_requires_exact_schema_keys_and_failure_policy(self):
        mutations = [lambda value: value.update(schema='kws-weak-phone-fit-reservation-v1'),
                     lambda value: value.update(undeclared_field=True),
                     lambda value: value.pop('budget_baseline_sha256'),
                     lambda value: value.update(automatic_retries=1),
                     lambda value: value.update(failure_releases_reservation=True),
                     lambda value: value.update(previous_global_fits=False),
                     lambda value: value.update(seed_index=False)]
        for index, change in enumerate(mutations):
            with self.subTest(index=index):
                root = self.root / ('w3-schema-' + str(index)); root.mkdir()
                fixture = TemporaryLedger(root)
                value = json.loads(Path(fixture.baseline['prior_fit_records'][4]['path']).read_bytes())
                change(value)
                fixture.redeclare_prior(4, value)
                with self.assertRaisesRegex(ValueError, 'ORIGINAL_W3_EXACT_RESERVATION_SCHEMA'):
                    fixture.reserve()
                self.assertEqual(fixture.new_records(), {})

    def test_w3_record_requires_canonical_bytes_and_content_sha_filename(self):
        for index, canonical_name, suffix in ((0, True, b' '), (1, False, b'')):
            with self.subTest(index=index):
                root = self.root / ('w3-content-' + str(index)); root.mkdir()
                fixture = TemporaryLedger(root)
                value = json.loads(Path(fixture.baseline['prior_fit_records'][4]['path']).read_bytes())
                value['training_protocol_sha256'] = 'a' * 64
                fixture.redeclare_prior(4, value, content_name=canonical_name, suffix=suffix)
                with self.assertRaisesRegex(ValueError, 'ORIGINAL_W3_CANONICAL_RESERVATION'):
                    fixture.reserve()
                self.assertEqual(fixture.new_records(), {})

    def test_w3_sequence_cannot_be_changed_with_valid_content_sha(self):
        value = json.loads(Path(self.fixture.baseline['prior_fit_records'][4]['path']).read_bytes())
        value['previous_global_fits'] = 2
        value['previous_global_reserved_updates'] = 4096
        self.fixture.redeclare_prior(4, value)
        with self.assertRaisesRegex(ValueError, 'PRIOR_ARM_RESERVATION_SEQUENCE_CHANGED'):
            self.fixture.reserve()
        self.assert_no_new()

    def test_w3_pair_must_share_protocol_corpus_and_baseline_identity(self):
        for index, name in enumerate(('training_protocol_sha256', 'corpus_sha256', 'budget_baseline_sha256')):
            with self.subTest(name=name):
                root = self.root / ('w3-identity-' + str(index)); root.mkdir()
                fixture = TemporaryLedger(root)
                value = json.loads(Path(fixture.baseline['prior_fit_records'][4]['path']).read_bytes())
                value[name] = 'a' * 64
                fixture.redeclare_prior(4, value)
                with self.assertRaisesRegex(ValueError, 'PRIOR_ARM_IDENTITY_CHANGED'):
                    fixture.reserve()
                self.assertEqual(fixture.new_records(), {})

    def test_w3_wrong_seed_or_duplicate_candidate_cannot_be_redeclared(self):
        for index, updates in enumerate(({'seed': 76003}, {'candidate': 'VOSEN', 'seed': 76002})):
            with self.subTest(index=index):
                root = self.root / ('w3-pair-' + str(index)); root.mkdir()
                fixture = TemporaryLedger(root)
                value = json.loads(Path(fixture.baseline['prior_fit_records'][4]['path']).read_bytes())
                value.update(updates)
                fixture.redeclare_prior(4, value)
                with self.assertRaisesRegex(ValueError, 'EXACT_W1R_W2_W3_PRIOR_CANDIDATE_PAIRS'):
                    fixture.reserve()
                self.assertEqual(fixture.new_records(), {})

    def test_prior_w3_failure_still_consumes_its_reserved_budget(self):
        value = json.loads(Path(self.fixture.baseline['prior_fit_records'][4]['path']).read_bytes())
        output = Path(value['output']); output.mkdir()
        write_json(output / 'FAILED.json', {'fixture_only': True, 'fit_failed': True})
        record, _, _ = self.fixture.reserve()
        self.assertEqual(record['previous_global_fits'], 6)
        self.assertEqual(record['previous_global_reserved_updates'], 12288)

    def test_unreviewed_concurrent_fit_and_non_fit_entry_are_rejected(self):
        foreign = self.fixture.ledger / ('fit-' + 'f' * 64 + '.json')
        write_json(foreign, {'arm': 'unreviewed', 'updates_reserved': 2048})
        with self.assertRaisesRegex(ValueError, 'UNREVIEWED_CONCURRENT_GLOBAL_BUDGET_CHANGE'):
            self.fixture.reserve()
        foreign.unlink()
        extra = self.fixture.ledger / 'unreviewed-claim.json'
        write_json(extra, {'unreviewed': True})
        with self.assertRaisesRegex(ValueError, 'UNREVIEWED_LEDGER_ENTRY'):
            self.fixture.reserve()
        self.assert_no_new()

    def test_new_reservation_byte_tampering_is_rejected(self):
        _, path, _ = self.fixture.reserve()
        Path(path).write_bytes(Path(path).read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'CONTENT_IDENTITY'):
            self.fixture.reserve('VOSEN')
        self.assertEqual(len(self.fixture.new_records()), 1)

    def test_canonical_renamed_reservation_cannot_change_sequence_provenance(self):
        value, path, _ = self.fixture.reserve()
        value['previous_global_fits'] = 0
        raw = b.canonical(value)
        replacement = self.fixture.ledger / ('fit-' + hashlib.sha256(raw).hexdigest() + '.json')
        replacement.write_bytes(raw); Path(path).unlink()
        with self.assertRaisesRegex(ValueError, 'RESERVATION_SEQUENCE_CHANGED'):
            self.fixture.reserve('VOSEN')

    def test_protocol_or_dataset_identity_cannot_change_mid_arm(self):
        self.fixture.reserve()
        with self.assertRaisesRegex(ValueError, 'NEW_ARM_IDENTITY_CHANGED'):
            self.fixture.reserve('VOSEN', protocol_sha='a' * 64)
        self.fixture.protocol['train_dataset']['sha256'] = 'b' * 64
        with self.assertRaisesRegex(ValueError, 'NEW_ARM_IDENTITY_CHANGED'):
            self.fixture.reserve('VOSEN', corpus_sha='b' * 64)
        self.assertEqual(len(self.fixture.new_records()), 1)

    def test_fixed_arm_seed_updates_and_output_contracts(self):
        original = copy.deepcopy(self.fixture.protocol)
        changes = [('arm', lambda p: p.update(arm='W2-native-request-phoneme-ctc-v1')),
                   ('seed', lambda p: p['training']['seeds'].update(MERO=76003)),
                   ('updates', lambda p: p['training'].update(updates_per_fit=4096)),
                   ('count', lambda p: p['training'].update(max_fits=3)),
                   ('output', lambda p: p['output_directories'].update(VOSEN=p['output_directories']['MERO']))]
        for name, change in changes:
            with self.subTest(name=name):
                self.fixture.protocol = copy.deepcopy(original); change(self.fixture.protocol)
                with self.assertRaises(ValueError):
                    self.fixture.reserve()
                self.assert_no_new()
        self.fixture.protocol = original
        old_output = json.loads(Path(self.fixture.baseline['prior_fit_records'][0]['path']).read_bytes())['output']
        self.fixture.protocol['output_directories']['MERO'] = old_output
        with self.assertRaisesRegex(ValueError, 'NO_OLD_ARM_OUTPUT_REUSE'):
            self.fixture.reserve()
        self.assert_no_new()

    def test_global_fit_and_update_caps_include_original_history(self):
        for index, (fits, updates) in enumerate(((10, 0), (0, 20480))):
            root = self.root / ('cap-' + str(index)); root.mkdir()
            fixture = TemporaryLedger(root, fits, updates)
            with self.assertRaisesRegex(ValueError, 'GLOBAL_BUDGET_EXHAUSTED'):
                fixture.reserve()
            self.assertEqual(fixture.new_records(), {})

    def test_symlinked_prior_pin_is_rejected(self):
        path = Path(self.fixture.baseline['prior_fit_records'][0]['path'])
        backup = self.root / 'prior-copy.json'
        path.rename(backup); path.symlink_to(backup)
        with self.assertRaisesRegex(ValueError, 'REGULAR_ABSOLUTE_PIN'):
            self.fixture.reserve()
        self.assert_no_new()

    def test_existing_lock_is_not_removed_or_retried(self):
        lock = self.fixture.ledger / '.allocation-lock'; lock.mkdir()
        with self.assertRaises(FileExistsError):
            self.fixture.reserve()
        self.assertTrue(lock.is_dir())
        self.assertEqual(self.fixture.new_records(), {})

    def test_concurrent_allocator_is_rejected_while_first_owns_lock(self):
        acquired, release = threading.Event(), threading.Event()
        original = b.validate_baseline
        def holding(protocol):
            acquired.set()
            self.assertTrue(release.wait(timeout=5))
            return original(protocol)
        with mock.patch.object(b, 'validate_baseline', side_effect=holding):
            with ThreadPoolExecutor(max_workers=1) as executor:
                first = executor.submit(self.fixture.reserve, 'MERO')
                try:
                    self.assertTrue(acquired.wait(timeout=5))
                    with self.assertRaises(FileExistsError):
                        self.fixture.reserve('VOSEN')
                finally:
                    release.set()
                first.result(timeout=5)
        self.assertEqual(len(self.fixture.new_records()), 1)
        self.assertFalse((self.fixture.ledger / '.allocation-lock').exists())


if __name__ == '__main__':
    unittest.main()
