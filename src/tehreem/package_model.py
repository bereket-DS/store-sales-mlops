"""Save the trained submission model as ONE MLflow pyfunc model that keeps the team
contract (src/common/contract.py). No training: it packs what the pipeline made.

    dvc repro pipelines/tehreem/dvc.yaml      # prepare -> train -> submit (once)
    python -m src.tehreem.package_model       # writes models/tehreem/best

Then the shared tool checks the contract and registers it:

    python -m src.common.registry models/tehreem/best --author tehreem --rmsle-val <score> --experiment store-sales-tehreem           # check only
    python -m src.common.registry models/tehreem/best --author tehreem --rmsle-val <score> --experiment store-sales-tehreem --upload  # to DagsHub
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd

from src.tehreem.features import KEYS, build_features
from src.tehreem.forecast_model import INPUT_COLUMNS, TehreemForecaster, TehreemModel
from src.tehreem.train import predict_sales
from src.tehreem.utils import DEFAULT_PARAMS, MODELS, PREPARED, ROOT, read_params

BOOSTER = MODELS / 'submission_model.txt'
# the code the model carries: only forecast_model.py (features are stored, not rebuilt)
CODE_FILES = ['src/__init__.py', 'src/tehreem/__init__.py', 'src/tehreem/forecast_model.py']


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--params', default=str(DEFAULT_PARAMS))
    parser.add_argument('--out', type=Path, default=MODELS / 'best')
    args = parser.parse_args()

    info_path = MODELS / 'model_info.json'
    for path in [PREPARED, BOOSTER, info_path]:
        if not path.exists():
            raise SystemExit(f'missing {path.relative_to(ROOT)} - run dvc repro pipelines/tehreem/dvc.yaml first')
    config = read_params(args.params)
    frame, features = build_features(pd.read_parquet(PREPARED), config['features'])
    info = json.loads(info_path.read_text())
    if (features != info['features'] or config['features'] != info['feature_config']
            or config['training'] != info['training_config']):
        raise SystemExit('configuration changed since training - run dvc repro first')
    booster = lgb.Booster(model_file=str(BOOSTER))
    if booster.feature_name() != features:
        raise SystemExit(f'{BOOSTER.relative_to(ROOT)} was trained with other features - run dvc repro first')

    # the same rows as submit(): history from start_date, the forecast window = rows without sales
    train = frame.loc[frame['sales'].notna() & (frame['date'] >= pd.Timestamp(config['training']['start_date']))]
    test = frame.loc[frame['sales'].isna()].sort_values('id')
    zero_days = int(config['training']['zero_history_days'])
    reference = predict_sales(booster, test, features, train, zero_days)

    future = test[features].copy()      # store_nbr, family are features too (categories)
    future.insert(0, 'key_family', test['family'].astype(str).to_numpy())
    future.insert(0, 'key_store', test['store_nbr'].astype('int64').to_numpy())
    future.insert(0, 'key_date', test['date'].to_numpy())
    start = train['date'].max() - pd.Timedelta(days=zero_days - 1)
    totals = train.loc[train['date'] >= start].groupby(KEYS, observed=True)['sales'].sum()
    inactive = totals[totals.eq(0)].reset_index()[KEYS]
    inactive = pd.DataFrame({'key_store': inactive['store_nbr'].astype('int64').to_numpy(),
                             'key_family': inactive['family'].astype(str).to_numpy()})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        tmp = Path(tmp)
        pack = tmp / 'tehreem'
        pack.mkdir()
        shutil.copy2(BOOSTER, pack / 'booster.txt')
        future.to_parquet(pack / 'future.parquet', index=False)
        inactive.to_parquet(pack / 'inactive.parquet', index=False)
        (pack / 'meta.json').write_text(json.dumps({
            'features': features,
            'categoricals': [c for c in features if isinstance(test[c].dtype, pd.CategoricalDtype)],
            'window_start': str(test['date'].min().date()),
            'window_end': str(test['date'].max().date()), 'zero_history_days': zero_days,
            'best_iteration': info['best_iteration'], 'git_sha': info.get('git_sha')}, indent=2))

        code = tmp / 'code'
        for rel in CODE_FILES:
            (code / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, code / rel)

        example = pd.read_csv(ROOT / 'data/raw/test.csv', usecols=INPUT_COLUMNS, nrows=5)
        signature = mlflow.models.infer_signature(example, TehreemForecaster(pack).predict(example))
        if args.out.exists():
            shutil.rmtree(args.out)
        import pyarrow
        mlflow.pyfunc.save_model(
            path=str(args.out), python_model=TehreemModel(), artifacts={'tehreem': str(pack)},
            code_paths=[str(code / 'src')], signature=signature, input_example=example,
            pip_requirements=[f'mlflow=={mlflow.__version__}', f'lightgbm=={lgb.__version__}',
                              f'pandas=={pd.__version__}', f'numpy=={np.__version__}',
                              f'pyarrow=={pyarrow.__version__}'])

    # reload the saved model the way the app does, and compare with submit()'s numbers
    rows = pd.read_csv(ROOT / 'data/raw/test.csv', usecols=INPUT_COLUMNS)
    pred = mlflow.pyfunc.load_model(str(args.out)).predict(rows)
    ref = pd.Series(reference, index=test['id'].to_numpy()).reindex(rows['id']).to_numpy()
    diff = float(np.abs(pred['sales'].to_numpy() - ref).max())
    size = sum(f.stat().st_size for f in args.out.rglob('*') if f.is_file()) / 1e6
    print(f'Saved {args.out.relative_to(ROOT)} ({size:.1f} MB)')
    print(f'Reloaded model vs submit() predictions: max difference {diff:.3g} on {len(pred):,} rows')
    print('Next: python -m src.common.registry models/tehreem/best --author tehreem '
          '--rmsle-val <score> --experiment store-sales-tehreem')


if __name__ == '__main__':
    main()
