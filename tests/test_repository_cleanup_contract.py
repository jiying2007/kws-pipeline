#!/usr/bin/env python3
from __future__ import annotations

import pathlib
import json
import re
import sys
import textwrap
import os
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / '.github' / 'workflows' / 'repository-cleanup.yml'


RETIRED_PATH_GLOBS = (
    'configs/shipping.xiaowo.json',
    'tools/verify_model_release.py',
    '.github/workflows/real-human-qualification.yml',
    '.github/workflows/target-dut-qualification.yml',
    '.github/workflows/development-generalization-*.yml',
    '.github/workflows/gru-*.yml',
    '.github/workflows/rnn-development-curriculum.yml',
    '.github/workflows/rnn-frozen-candidate-qualification.yml',
    '.github/workflows/resumable-development-curriculum.yml',
    '.github/workflows/development-round-segment.yml',
    'configs/qualification.evidence.example.json',
    'configs/training/development-generalization-v1.json',
    'configs/training/xiaowo.gru-development-*.json',
    'configs/training/xiaowo.rnn-development-*.json',
    'training/iterate_gru_development.py',
    'training/run_gru_development*.py',
    'training/train_gru_ctc.py',
    'training/export_gru_model.py',
    'training/gru_model.py',
    'training/qualify_frozen_gru_formal.py',
    'training/validate_frozen_gru_candidate.py',
    'training/iterate_rnn_development.py',
    'training/run_rnn_development.py',
    'training/qualify_frozen_rnn_formal.py',
    'training/validate_frozen_rnn_candidate.py',
    'training/development_resume.py',
    'training/development_loss_controller.py',
    'training/frozen_speech_ablation.py',
    'training/startup_context_*.py',
    'training/preceding_context_*.py',
    'training/select_context_checkpoint.py',
    'training/iterate.py',
    'training/prototype_model.py',
    'training/build_domain_prototype.py',
    'training/surrogate_score.py',
    'tools/build_kws_v2_generalization_plan.py',
    'tools/*development_generalization*.py',
    'tools/run_development_generalization_*.py',
    'tools/*gru*development*.py',
    'tools/*gru*frozen*.py',
    'tools/kws_wav_gru.c',
    'tools/*rnn*development*.py',
    'tools/*rnn*frozen*.py',
    'tools/diagnose_decoder_retention_curve.py',
    'tools/report_frozen_qualification_gate.py',
    'tools/build_vocab.py',
    'tests/test_gru_*.py',
    'tests/test_frozen_speech_ablation.py',
    'tests/test_startup_context.py',
    'tests/test_preceding_context*.py',
    'tests/test_context_checkpoint_selection.py',
    'tests/test_decoder_retention_curve.py',
    'tests/test_report_frozen_qualification_gate.py',
    'tests/test_development_loss_controller.py',
    'experiments/model_family/fresh_validation_registry.json',
    'experiments/model_family/shadow_arena_registry.json',
    'docs/KWS_RESEARCH_RESET.md',
)

REQUIRED_AUTHORITY_PATHS = (
    'configs/research/two-keyword-synthetic-comparator.json',
    'configs/training/xiaowo.torch-domain.json',
    'configs/training/kws-v2-efficient-encoder-closure-v1.json',
    '.github/workflows/model-training.yml',
    '.github/workflows/model-training-preflight.yml',
    '.github/workflows/product-development-experiment.yml',
    '.github/workflows/product-training-data-contract.yml',
    'configs/research-baseline.xiaowo.json',
)


REQUIRED_RETAINED_PATHS = (
    'docs/research/KWS_RESEARCH_RESET.md',
)


REQUIRED_ACTIVE_PATHS = (
    'configs/nightly.xiaowo-frozen-model.json',
    'training/adversarial_refinement.py',
    'training/fit_domain_prototype.py',
    'training/fit_prototype.py',
    'training/qualification_failure_replay.py',
    'training/render_qualification_holdout.py',
)


REQUIRED_RETAINED_DESIGN_BRANCHES = (
    'feat/decoder-boundary-requalification-v1',
    'training/keyword-set-contract-v1',
    'training/keyword-set-identity-v1',
)


REQUIRED_EXPLICIT_RETIRED_BRANCHES = (
    'audit/enforce-claims-and-rnn-contract',
    'audit/enforce-workflow-references',
    'fix/replay-provider-semantic-identity-v1',
    'feat/development-preflight-experiment-trigger-v1',
    'eval/boundary-continuity-correct-labels',
    'obs/acoustic-runtime-correlation-v1',
    'training/refinement-keyword-balance-v2-rebase',
    'training/balanced-calibration-fallback-rebase2',
    'training/bounded-warm-start-rounds-rebase3',
    'training/defer-base-qualification-rebase2',
    'training/parallel-calibration-trials-rebase4',
    'training/render-required-domain-splits-v2-rebase',
    'training/render-required-domain-splits-rebase2',
    'training/merge-calibration-test-curriculum-v4',
    'training/merge-calibration-test-curriculum-v3',
    'training/merge-calibration-test-curriculum-v2',
    'training/bounded-warm-start-rounds-rebase2',
    'training/adapt-replay-for-custom-keywords',
    'training/defer-base-qualification-rebase',
    'training/parallel-calibration-trials-rebase3',
    'training/parallel-calibration-trials-rebase2',
    'training/reuse-product-materialization-v2',
    'training/rotate-product-train-acoustics-rebase',
    'training/accelerate-development-loop-v2',
)


def folded_env_items(source: str, key: str) -> tuple[str, ...]:
    marker = f'  {key}: >-\n'
    assert marker in source, f'workflow env block missing: {key}'
    tail = source.split(marker, 1)[1]
    values: list[str] = []
    for line in tail.splitlines():
        if not line.startswith('    '):
            break
        value = line.strip()
        if value:
            values.append(value)
    return tuple(values)


def check_delete_lease(delete_command: str) -> None:
    """Execute the workflow's exact push against local-only disposable remotes."""
    with tempfile.TemporaryDirectory(prefix='cleanup-lease-test-') as tmp:
        root = pathlib.Path(tmp)
        remote, writer, graph = (root / name for name in ('remote.git', 'writer', 'graph'))
        env = dict(os.environ, GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull,
                   GIT_TERMINAL_PROMPT='0')

        def git(*args: str) -> str:
            return subprocess.check_output(['git', *map(str, args)], env=env,
                                           stderr=subprocess.PIPE, text=True).strip()

        git('init', '--bare', remote)
        git('init', writer)
        git('-C', writer, 'config', 'user.name', 'Synthetic Test')
        git('-C', writer, 'config', 'user.email', 'test@example.invalid')
        git('-C', writer, 'commit', '--allow-empty', '-m', 'A')
        a = git('-C', writer, 'rev-parse', 'HEAD')
        branch = 'cleanup/synthetic-lease'
        git('-C', writer, 'remote', 'add', 'origin', remote)
        git('-C', writer, 'push', 'origin', f'HEAD:refs/heads/{branch}')
        git('clone', '--bare', remote, graph)
        # A passed the workflow's last preflight. Another writer moves it to B
        # before deletion. The production command must reject the stale lease.
        checked = git('ls-remote', '--heads', remote, f'refs/heads/{branch}').split()[0]
        assert checked == a
        git('-C', writer, 'commit', '--allow-empty', '-m', 'B concurrent push')
        b = git('-C', writer, 'rev-parse', 'HEAD')
        git('-C', writer, 'push', 'origin', f'HEAD:refs/heads/{branch}')

        def delete(expected: str) -> subprocess.CompletedProcess:
            return subprocess.run(['bash', '-e', '-c', delete_command],
                                  env=dict(env, graph=str(graph), branch=branch, sha=expected),
                                  capture_output=True, text=True)

        raced = delete(a)
        assert raced.returncode != 0, 'stale-SHA deletion unexpectedly succeeded'
        assert git('--git-dir', remote, 'rev-parse', f'refs/heads/{branch}') == b
        # A fresh exact lease may delete only this synthetic local branch.
        matched = delete(b)
        assert matched.returncode == 0, matched.stderr
        assert not git('ls-remote', '--heads', remote, f'refs/heads/{branch}')
        print('cleanup lease: stale A rejected, concurrent B preserved, exact B accepted')



def check_active_run_queries(source: str) -> None:
    """Run the actual production pagination guard with a network-free gh stub."""
    function = re.search(r'          active_runs_present\(\) \{.*?\n          \}',
                         source, re.S).group()
    for assignment in ('active_runs="$(active_runs_present "$branch")"',
                       'latest_active_runs="$(active_runs_present "$branch")"'):
        assert len(re.findall(r'^\s*' + re.escape(assignment) + r'$', source, re.M)) == 1, assignment
    assert 'continue-on-error:' not in source
    states = ('queued', 'in_progress', 'requested', 'waiting', 'pending', 'future_nonterminal')
    with tempfile.TemporaryDirectory(prefix='cleanup-active-runs-') as tmp:
        root = pathlib.Path(tmp)
        stub = root / 'gh'
        stub.write_text(f'#!{sys.executable}\n' + textwrap.dedent("""
            import json, os, pathlib, sys
            args = sys.argv[1:]
            assert args[:6] == ['api', '--paginate', '--slurp', '-X', 'GET', 'repos/test/synthetic/actions/runs'], args
            fields = dict(args[index + 1].split('=', 1) for index, value in enumerate(args) if value == '-f')
            assert fields == {'branch': 'research/synthetic-active', 'per_page': '100'}, fields
            fixture = json.loads((pathlib.Path(os.environ['MOCK_ROOT']) / 'fixture.json').read_text())
            print(fixture['response'])
            sys.exit(fixture.get('exit_code', 0))
        """))
        stub.chmod(0o755)
        env = {'PATH': f'{root}:/usr/bin:/bin', 'MOCK_ROOT': str(root),
               'GITHUB_REPOSITORY': 'test/synthetic', 'branch': 'research/synthetic-active'}
        script = function + '\nactive_runs="$(active_runs_present "$branch")"\nprintf "AFTER_CHECK:%s\\n" "$active_runs"\n'

        def probe(response, code=0):
            if not isinstance(response, str):
                response = json.dumps(response)
            (root / 'fixture.json').write_text(json.dumps(dict(response=response, exit_code=code)))
            return subprocess.run(['bash', '-e', '-u', '-o', 'pipefail', '-c', script],
                                  env=env, capture_output=True, text=True)

        def pages(history):
            return [dict(total_count=len(history), workflow_runs=history[i:i + 100])
                    for i in range(0, len(history), 100)] or [dict(total_count=0, workflow_runs=[])]

        history = [dict(id=index, status='completed', head_branch=env['branch']) for index in range(3700)]
        for complete in ([], history[:100], history):
            inactive = probe(pages(complete))
            assert inactive.returncode == 0 and inactive.stdout.strip() == 'AFTER_CHECK:0', inactive.stderr
        for state in states:
            for preceding in (history[:100], history):
                active = probe(pages(preceding + [dict(id=3701, status=state, head_branch=env['branch'])]))
                assert active.returncode == 0 and active.stdout.strip() == 'AFTER_CHECK:1', (state, active.stderr)

        # Real filtered searches may cap at 1,000 rows. Treat any missing pages,
        # truncation, concurrent count change or duplicate page as unsafe.
        truncated = pages(history)[:10]
        inconsistent = pages(history[:101])
        inconsistent[-1]['total_count'] = 102
        duplicate = pages(history[:101])
        duplicate[-1]['workflow_runs'][0]['id'] = 0
        invalid = (
            '', '   ', 'not-json', 'null', '[]', '{}',
            json.dumps(pages([])) + '\n' + json.dumps(pages([])),
            [dict(total_count=None, workflow_runs=[])],
            [dict(total_count=True, workflow_runs=[])],
            [dict(total_count='0', workflow_runs=[])],
            [dict(total_count=-1, workflow_runs=[])],
            [dict(total_count=0.5, workflow_runs=[])],
            [dict(total_count=0)], [dict(total_count=0, workflow_runs=None)],
            [dict(total_count=1, workflow_runs=[])],
            [dict(total_count=101, workflow_runs=history[:101])],
            [dict(total_count=1, workflow_runs=[dict(id=1, status='waiting', head_branch='another-branch')])],
            [dict(total_count=1, workflow_runs=[dict(id=1, head_branch=env['branch'])])],
            [dict(total_count=1, workflow_runs=[dict(id=1, status='', head_branch=env['branch'])])],
            [dict(total_count=1, workflow_runs=[dict(status='completed', head_branch=env['branch'])])],
            truncated, inconsistent, duplicate,
        )
        for response in invalid:
            failed = probe(response)
            assert failed.returncode != 0 and 'AFTER_CHECK' not in failed.stdout, (str(response)[:200], failed)
        for code in (1, 22, 124):  # permission/rate-limit failure and timeout
            failed = probe(pages([]), code)
            assert failed.returncode != 0 and 'AFTER_CHECK' not in failed.stdout, code
    print('cleanup active runs: all 5 unfinished/future states on page 38 retained; truncation, malformed/API errors fail closed')


def main() -> int:
    source = WORKFLOW.read_text(encoding='utf-8')

    retired_branches = set(folded_env_items(source, 'RETIRED_BRANCHES'))
    retained_design_branches = set(folded_env_items(source, 'RETAINED_DESIGN_BRANCHES'))
    for branch in REQUIRED_RETAINED_DESIGN_BRANCHES:
        assert branch in retained_design_branches, f'retained design branch missing: {branch}'
        assert branch not in retired_branches, f'retained design branch also retired: {branch}'

    for branch in REQUIRED_EXPLICIT_RETIRED_BRANCHES:
        assert branch in source, f'explicit retired branch missing: {branch}'

    for pattern in RETIRED_PATH_GLOBS:
        matches = sorted(path.relative_to(ROOT).as_posix() for path in ROOT.glob(pattern))
        assert not matches, f'retired execution path returned: {pattern}: {matches}'

    for relative in REQUIRED_AUTHORITY_PATHS:
        path = ROOT / relative
        assert path.is_file(), f'retained scientific source contract missing: {relative}'

    for relative in REQUIRED_RETAINED_PATHS:
        path = ROOT / relative
        assert path.is_file(), f'retained historical evidence missing: {relative}'

    for relative in REQUIRED_ACTIVE_PATHS:
        path = ROOT / relative
        assert path.is_file(), f'active execution path missing: {relative}'

    refinement = (ROOT / 'training' / 'adversarial_refinement.py').read_text(encoding='utf-8')
    assert 'from qualification_failure_replay import (' in refinement
    assert 'render_qualification_failure_replay(' in refinement

    domain_loop = (ROOT / 'training' / 'iterate_domain.py').read_text(encoding='utf-8')
    assert 'fit_domain_prototype(' in domain_loop

    domain_prototype = (ROOT / 'training' / 'fit_domain_prototype.py').read_text(encoding='utf-8')
    assert 'from fit_prototype import (' in domain_prototype

    nightly = (ROOT / '.github' / 'workflows' / 'far-nightly.yml').read_text(encoding='utf-8')
    assert 'NIGHTLY_CONFIG: configs/nightly.xiaowo-frozen-model.json' in nightly

    release_qualification = (ROOT / 'tests' / 'test_release_qualification.py').read_text(encoding='utf-8')
    assert 'ROOT / "training" / "render_qualification_holdout.py"' in release_qualification

    for prefix in (
        'feature/', 'feat/', 'fix/', 'audit/', 'cleanup/', 'eval/',
        'exp/', 'experiment/', 'infra/', 'obs/', 'perf/', 'research/',
        'training/',
    ):
        assert prefix in source, f'repository cleanup safe prefix missing: {prefix}'

    assert 'CLOSED_PR_RETENTION_DAYS: "7"' in source

    for needle in (
        'manual_review=0',
        'manual_review=$((manual_review + 1))',
        'manual-review: ${branch} (diverged from ${default_branch}; no exact-head closed PR provenance)',
        'manual_review=${manual_review}',
        'retained_design=0',
        'retained_design=$((retained_design + 1))',
        'skip retained design: ${branch}',
        'retained_design=${retained_design}',
    ):
        assert needle in source, f'manual-review observability contract missing: {needle}'

    for needle in (
        '[[ "${branch}" == "${default_branch}" ]] && continue',
        'if [[ "${protected}" == "true" ]]',
        '-f state=open -f head="${owner}:${branch}"',
        'skip open PR: ${branch}',
        'is_retained_design "${branch}"',
        'latest_sha=',
        'latest_open_prs=',
        'latest_active_runs=',
        '"${latest_sha}" != "${sha}"',
        '"${latest_open_prs}" != "0"',
        '"${latest_active_runs}" != "0"',
        'skip race: ${branch} changed while cleanup was running',
    ):
        assert needle in source, f'repository cleanup safety guard missing: {needle}'

    for needle in (
        '-f state=closed -f head="${owner}:${branch}"',
        'select(.merged_at != null and .head.sha == $sha)',
        'select(.merged_at == null and .head.sha == $sha)',
        '.closed_at',
        'retention_seconds="$((CLOSED_PR_RETENTION_DAYS * 86400))"',
        'age_seconds="$((now_epoch - closed_epoch))"',
        'closed-unmerged PR head older than ${CLOSED_PR_RETENTION_DAYS}d',
        'skip recently closed PR head: ${branch}',
    ):
        assert needle in source, f'closed-PR reclamation contract missing: {needle}'

    assert 'is_explicitly_retired "${branch}"' in source
    delete_line = 'git -C "${graph}" push --quiet --force-with-lease="refs/heads/${branch}:${sha}" origin ":refs/heads/${branch}"'
    assert source.count(delete_line) == 1, 'branch deletion must have one guarded owner'

    assert 'not atomic with deletion' in source
    check_delete_lease(delete_line)
    check_active_run_queries(source)

    print('test_repository_cleanup_contract: ok')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
