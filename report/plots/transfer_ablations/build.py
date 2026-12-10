"""Build the audited action-coverage matrix, failed transfer plot and appendix preview."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FIGURES = ROOT / 'report/figs'
MOTION = ROOT / 'media/motion_distance_all_v2'
HAMMER = ROOT / 'runs_gpu/hammer_source_only_h4_bestval_v2/summary'
TASKS = ['pen', 'relocate', 'door', 'hammer']


def compile_tex(source, name, cwd, env):
    with tempfile.TemporaryDirectory(prefix='adroit-appendix-') as temp:
        for _ in range(2):
            result = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error',
                                     '-output-directory', temp, str(source)], cwd=cwd, env=env,
                                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if result.returncode:
                (HERE / f'{name}-error.log').write_text(result.stdout)
                raise RuntimeError(result.stdout[-3500:])
        log = Path(temp, source.stem + '.log').read_text()
        assert 'Missing character:' not in log
        assert 'There were undefined references' not in log
        (HERE / f'{name}.log').write_text(log)
        shutil.copy2(Path(temp, source.stem + '.pdf'), FIGURES / f'{name}.pdf')
    subprocess.run(['pdftoppm', '-png', '-singlefile', '-r', '180', str(FIGURES / f'{name}.pdf'),
                    str(FIGURES / name)], check=True, stdout=subprocess.DEVNULL)


def main():
    assert json.loads((MOTION / 'validation.json').read_text())['checks_passed']
    audit = json.loads((HAMMER / 'validation.json').read_text())
    assert audit['checks_passed'] and audit['completed_ppo'] == 9
    assert audit['frozen_source_weights_verified'] and not audit['refit_after_selection']
    hashes = json.loads((MOTION / 'artifact_hashes.json').read_text())
    for name in ['matrix_mean.csv', 'matrix_std.csv']:
        assert hashlib.sha256((MOTION / name).read_bytes()).hexdigest() == hashes[name]
    mean = pd.read_csv(MOTION / 'matrix_mean.csv', index_col=0)
    sd = pd.read_csv(MOTION / 'matrix_std.csv', index_col=0)
    records = [dict(x=x, y=y, source=source, target=target,
                    distance=mean.loc[source, target], sd=sd.loc[source, target])
               for y, source in enumerate(TASKS) for x, target in enumerate(TASKS)]
    pd.DataFrame(records).to_csv(HERE / 'matrix.csv', index=False, float_format='%.10f')
    raw = pd.read_csv(HAMMER / 'per_seed.csv')
    curves = pd.read_csv(HAMMER / 'learning_curves.csv')
    assert len(raw) == 9 and raw.groupby('source').size().eq(3).all()
    assert raw.late_success.eq(0).all() and curves.success.eq(0).all()
    summary = raw.groupby('source').agg(success_percent=('late_success', 'mean'),
                                       sd_percent=('late_success', 'std'), n=('seed', 'size'))
    summary[['success_percent', 'sd_percent']] *= 100
    summary = summary.loc[['pen', 'relocate', 'door']].reset_index()
    summary.insert(0, 'source_index', [0, 1, 2])
    summary.to_csv(HERE / 'hammer.csv', index=False, float_format='%.10f')
    shutil.copy2(HAMMER / 'per_seed.csv', HERE / 'hammer_per_seed.csv')
    shutil.copy2(HAMMER / 'learning_curves.csv', HERE / 'hammer_learning.csv')
    provenance = dict(
        sources={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                 [MOTION / 'matrix_mean.csv', MOTION / 'matrix_std.csv', MOTION / 'config.json',
                  HAMMER / 'per_seed.csv', HAMMER / 'learning_curves.csv', HAMMER / 'validation.json']},
        matrix=dict(protocol='All 25 demos per source and target; diagonal fixed to zero by convention.',
                    metric='min_source ||target-source||^2 / 96, equal weight per target trajectory',
                    reference_chunks=3000, reference_chunks_per_trajectory=120,
                    subsampling_seeds=list(range(10)), display='Mean distance, three decimals; full mean/SD in CSV.'),
        hammer=dict(group='hammer_source_only_h4_bestval_v2', completed=9, seeds=[0, 1, 2],
                    horizon=4, conditioning='none', latent_dim=8, interface='shared24 plus direct2 arm commands',
                    source_train_demos=20, source_validation_demos=5, target_demos=0,
                    checkpoint='actual best-validation ELBO weights; no refit',
                    success='Mean of last three GPU evaluations per seed, then mean and sample SD over three seeds.',
                    all_recorded_evaluations_zero=True),
    )
    (HERE / 'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    env = dict(os.environ)
    texmf = ROOT / '.tools/texlive-local/usr/share/texlive/texmf-dist'
    if texmf.exists():
        env['TEXMFHOME'] = str(texmf)
    FIGURES.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(compile_tex, HERE / source, name, HERE, env) for source, name in
                   [('matrix.tex', 'fig_transfer_action_coverage'), ('hammer.tex', 'fig_transfer_hammer_source_only')]]
        for future in futures:
            future.result()
    compile_tex(HERE / 'appendix_preview.tex', 'transfer_appendix_preview', ROOT / 'report', env)
    appendix = ROOT / 'report/sections/transfer_appendix.tex'
    shutil.copy2(appendix, HERE / 'appendix.tex')
    with zipfile.ZipFile(FIGURES / 'transfer_appendix_source.zip', 'w', zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(HERE.iterdir()):
            if path.suffix in ['.tex', '.csv', '.json', '.md', '.py']:
                bundle.write(path, 'transfer_ablations/' + path.name)
        for name in ['fig_transfer_action_coverage', 'fig_transfer_hammer_source_only', 'transfer_appendix_preview']:
            bundle.write(FIGURES / f'{name}.pdf', f'transfer_ablations/{name}.pdf')
    print('Compiled both appendix figures and appendix preview; all source data audited.')


if __name__ == '__main__':
    main()
