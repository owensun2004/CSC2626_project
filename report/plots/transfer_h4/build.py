"""Export the current main result table and compile its TikZ/PGFPlots figure."""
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
SOURCE = HERE / 'source_summary.csv'
SEEDS = HERE / 'source_per_seed.csv'
FIGURES = ROOT / 'report/figs'
TASKS = ['pen', 'relocate', 'door', 'hammer']


def main():
    summary = pd.read_csv(SOURCE)
    assert len(summary) == 52 and summary.n.eq(3).all()
    assert not summary.duplicated(['target', 'method', 'budget']).any()
    # Tidy table retains full, unclipped SD and cohort provenance.
    tidy = summary[['target', 'method', 'budget', 'horizon', 'mean', 'sd', 'n', 'interface', 'study']].copy()
    tidy['mean'] *= 100
    tidy['sd'] *= 100
    tidy = tidy.rename(columns={'target': 'task', 'budget': 'training_demos',
                                'mean': 'success_percent', 'sd': 'sd_percent'})
    tidy.to_csv(HERE / 'results.csv', index=False, float_format='%.10f')
    shutil.copy2(SEEDS, HERE / 'per_seed.csv')
    data = pd.DataFrame({'demos': [0, 2, 4, 8, 16, 20]})
    for task in TASKS:
        for method, label in [('vae_scratch', 'scratch'), ('vae_pretrained', 'pretrained')]:
            frame = summary[(summary.target == task) & (summary.method == method)].sort_values('budget')
            assert frame.budget.tolist() == data.demos.tolist()
            mean, sd = frame['mean'].to_numpy()*100, frame.sd.to_numpy()*100
            data[f'{task}_{label}'] = mean
            data[f'{task}_{label}_sd'] = sd
            # Only the displayed whiskers are truncated at the physical bounds.
            data[f'{task}_{label}_minus'] = [min(m, s) for m, s in zip(mean, sd)]
            data[f'{task}_{label}_plus'] = [min(100-m, s) for m, s in zip(mean, sd)]
        baseline = summary[(summary.target == task) & (summary.method == 'full')].iloc[0]
        data[f'{task}_full'] = baseline['mean']*100
        data[f'{task}_full_low'] = max(0, baseline['mean']-baseline.sd)*100
        data[f'{task}_full_high'] = min(1, baseline['mean']+baseline.sd)*100
    data.to_csv(HERE / 'data.csv', index=False, float_format='%.10f')
    provenance = dict(
        sources={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [SOURCE, SEEDS]},
        policies=144, raw_reference_policies=12, seeds=3, uncertainty='sample SD',
        layout='2x2, one report column', renderer='TikZ/PGFPlots',
        success='Per-seed mean of last three GPU evaluations, then mean over seeds.',
        bounds='Means and SD unchanged in results.csv; displayed error bars and baseline bands clipped to [0,100].',
        replacements='Scratch N=20 uses Owen for Pen, Door, Hammer; other plotted values unchanged.',
        cohort_details='Owen N=20 uses fixed seed-0 VAE, three PPO seeds; other scratch points vary VAE/PPO seeds.',
    )
    (HERE / 'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    env = dict(os.environ)
    local_texmf = ROOT / '.tools/texlive-local/usr/share/texlive/texmf-dist'
    if local_texmf.exists():
        env['TEXMFHOME'] = str(local_texmf)
    FIGURES.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='adroit-transfer-h4-') as temp:
        for _ in range(2):
            result = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error',
                                     '-output-directory', temp, 'main.tex'], cwd=HERE, env=env,
                                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if result.returncode:
                (HERE / 'build-error.log').write_text(result.stdout)
                raise RuntimeError(result.stdout[-5000:])
        log = Path(temp, 'main.log').read_text()
        assert 'Missing character:' not in log
        assert 'There were undefined references' not in log
        shutil.copy2(Path(temp, 'main.pdf'), FIGURES / 'fig_transfer_h4.pdf')
        (HERE / 'build.log').write_text(log)
    subprocess.run(['pdftoppm', '-png', '-singlefile', '-r', '180', str(FIGURES / 'fig_transfer_h4.pdf'),
                    str(FIGURES / 'fig_transfer_h4')], check=True, stdout=subprocess.DEVNULL)
    with zipfile.ZipFile(FIGURES / 'fig_transfer_h4_source.zip', 'w', zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(HERE.iterdir()):
            if path.suffix in ['.tex', '.csv', '.json', '.md', '.py']:
                bundle.write(path, 'transfer_h4/' + path.name)
        bundle.write(FIGURES / 'fig_transfer_h4.pdf', 'transfer_h4/fig_transfer_h4.pdf')
    print('Compiled report/figs/fig_transfer_h4.pdf from PGFPlots and CSV (52 settings, 156 policies).')


if __name__ == '__main__':
    main()
