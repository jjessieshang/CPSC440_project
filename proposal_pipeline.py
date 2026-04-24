from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import logsumexp
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import MaxAbsScaler


REPORT_COLUMNS = [
    "REPORT_ID",
    "REPORT_NO",
    "VERSION_NO",
    "DATRECEIVED",
    "DATINTRECEIVED",
    "MAH_NO",
    "REPORT_TYPE_CODE",
    "REPORT_TYPE_ENG",
    "REPORT_TYPE_FR",
    "GENDER_CODE",
    "GENDER_ENG",
    "GENDER_FR",
    "AGE",
    "AGE_Y",
    "AGE_UNIT_ENG",
    "AGE_UNIT_FR",
    "OUTCOME_CODE",
    "OUTCOME_ENG",
    "OUTCOME_FR",
    "WEIGHT",
    "WEIGHT_UNIT_ENG",
    "WEIGHT_UNIT_FR",
    "HEIGHT",
    "HEIGHT_UNIT_ENG",
    "HEIGHT_UNIT_FR",
    "SERIOUSNESS_CODE",
    "SERIOUSNESS_ENG",
    "SERIOUSNESS_FR",
    "DEATH",
    "DISABILITY",
    "CONGENITAL_ANOMALY",
    "LIFE_THREATENING",
    "HOSP_REQUIRED",
    "OTHER_MEDICALLY_IMP_COND",
    "REPORTER_TYPE_ENG",
    "REPORTER_TYPE_FR",
    "SOURCE_CODE",
    "SOURCE_ENG",
    "SOURCE_FR",
    "E2B_IMP_SAFETYREPORT_ID",
    "AUTHORITY_NUMB",
    "COMPANY_NUMB",
]

REPORT_DRUG_COLUMNS = [
    "REPORT_DRUG_ID",
    "REPORT_ID",
    "DRUG_PRODUCT_ID",
    "DRUGNAME",
    "DRUGINVOLV_ENG",
    "DRUGINVOLV_FR",
    "ROUTEADMIN_ENG",
    "ROUTEADMIN_FR",
    "UNIT_DOSE_QTY",
    "DOSE_UNIT_ENG",
    "DOSE_UNIT_FR",
    "FREQUENCY",
    "FREQ_TIME",
    "FREQUENCY_TIME_ENG",
    "FREQUENCY_TIME_FR",
    "FREQ_TIME_UNIT_ENG",
    "FREQ_TIME_UNIT_FR",
    "THERAPY_DURATION",
    "THERAPY_DURATION_UNIT_ENG",
    "THERAPY_DURATION_UNIT_FR",
    "DOSAGEFORM_ENG",
    "DOSAGEFORM_FR",
]

REACTION_COLUMNS = [
    "REACTION_ID",
    "REPORT_ID",
    "DURATION",
    "DURATION_UNIT_ENG",
    "DURATION_UNIT_FR",
    "PT_NAME_ENG",
    "PT_NAME_FR",
    "SOC_NAME_ENG",
    "SOC_NAME_FR",
    "MEDDRA_VERSION",
]

INDICATION_COLUMNS = [
    "REPORT_DRUG_ID",
    "REPORT_ID",
    "DRUG_PRODUCT_ID",
    "DRUGNAME",
    "INDICATION_NAME_ENG",
    "INDICATION_NAME_FR",
]

INGREDIENT_COLUMNS = [
    "DRUG_PRODUCT_INGREDIENT_ID",
    "DRUG_PRODUCT_ID",
    "DRUGNAME",
    "ACTIVE_INGREDIENT_ID",
    "ACTIVE_INGREDIENT_NAME",
]

PATIENT_NUMERIC_COLS = ["AGE_Y", "WEIGHT", "HEIGHT"]
COUNT_COLS = [
    "drug_count",
    "unique_drug_count",
    "suspect_drug_count",
    "concomitant_drug_count",
    "interacting_drug_count",
    "reaction_count",
    "unique_reaction_count",
    "unique_soc_count",
    "indication_count",
    "unique_indication_count",
    "active_ingredient_count",
]
CATEGORICAL_COLS = [
    "GENDER_ENG",
    "REPORT_TYPE_ENG",
    "REPORTER_TYPE_ENG",
    "SOURCE_ENG",
]


@dataclass(frozen=True)
class ModelingConfig:
    data_dir: Path = Path("drug_data")
    max_reports: int | None = 100_000
    random_state: int = 42
    top_ingredients: int = 60
    top_reactions: int = 50
    top_indications: int = 30
    test_size: float = 0.15
    val_size: float = 0.15
    mixture_components: tuple[int, ...] = (4, 8, 12)
    mixture_max_iter: int = 20
    mixture_batch_size: int = 25_000
    chunksize: int = 250_000


@dataclass(frozen=True)
class ReportDataset:
    frame: pd.DataFrame
    y: np.ndarray
    fixed_binary_matrix: sparse.csr_matrix
    fixed_binary_feature_names: list[str]
    patient_numeric_cols: list[str]
    count_cols: list[str]


@dataclass(frozen=True)
class DataSplit:
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


@dataclass(frozen=True)
class MatrixBundle:
    strategy: str
    X_train: sparse.csr_matrix
    X_val: sparse.csr_matrix
    X_test: sparse.csr_matrix
    X_train_binary: sparse.csr_matrix
    X_val_binary: sparse.csr_matrix
    X_test_binary: sparse.csr_matrix
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    binary_feature_names: list[str]


def _read_table(
    path: Path,
    columns: Sequence[str],
    *,
    usecols: Sequence[str] | None = None,
    chunksize: int | None = None,
) -> pd.DataFrame | Iterable[pd.DataFrame]:
    return pd.read_csv(
        path,
        sep="$",
        quotechar='"',
        header=None,
        names=list(columns),
        usecols=list(usecols) if usecols is not None else None,
        na_values=[""],
        keep_default_na=True,
        engine="c",
        chunksize=chunksize,
        low_memory=False,
    )


def _filter_large_table(
    path: Path,
    columns: Sequence[str],
    report_ids: Sequence[int],
    *,
    usecols: Sequence[str],
    chunksize: int,
) -> pd.DataFrame:
    report_id_set = set(int(report_id) for report_id in report_ids)
    pieces: list[pd.DataFrame] = []

    for chunk in _read_table(path, columns, usecols=usecols, chunksize=chunksize):
        filtered = chunk[chunk["REPORT_ID"].isin(report_id_set)]
        if not filtered.empty:
            pieces.append(filtered)

    if not pieces:
        return pd.DataFrame(columns=list(usecols))

    return pd.concat(pieces, ignore_index=True)


def _sample_reports(reports: pd.DataFrame, max_reports: int, random_state: int) -> pd.DataFrame:
    if len(reports) <= max_reports:
        return reports.reset_index(drop=True)

    sample_idx, _ = train_test_split(
        np.arange(len(reports)),
        train_size=max_reports,
        stratify=reports["target"],
        random_state=random_state,
    )
    sample_idx = np.sort(sample_idx)
    return reports.iloc[sample_idx].reset_index(drop=True)


def _make_indicator_matrix(
    rows: pd.DataFrame,
    row_ids: Sequence[int],
    value_col: str,
    values: Sequence[str],
    *,
    prefix: str,
) -> tuple[sparse.csr_matrix, list[str]]:
    if not values:
        empty = sparse.csr_matrix((len(row_ids), 0), dtype=np.float32)
        return empty, []

    row_lookup = pd.Series(np.arange(len(row_ids)), index=pd.Index(row_ids))
    value_lookup = {value: idx for idx, value in enumerate(values)}

    encoded = (
        rows[["REPORT_ID", value_col]]
        .dropna()
        .drop_duplicates()
        .assign(
            _row=lambda frame: frame["REPORT_ID"].map(row_lookup),
            _col=lambda frame: frame[value_col].map(value_lookup),
        )
        .dropna(subset=["_row", "_col"])
    )

    matrix = sparse.coo_matrix(
        (
            np.ones(len(encoded), dtype=np.float32),
            (
                encoded["_row"].astype(int).to_numpy(),
                encoded["_col"].astype(int).to_numpy(),
            ),
        ),
        shape=(len(row_ids), len(values)),
        dtype=np.float32,
    ).tocsr()

    feature_names = [f"{prefix}={value}" for value in values]
    return matrix, feature_names


def _make_categorical_matrix(frame: pd.DataFrame, columns: Sequence[str]) -> tuple[sparse.csr_matrix, list[str]]:
    dummy_frame = pd.get_dummies(
        frame[list(columns)].fillna("Unknown"),
        prefix=list(columns),
        prefix_sep="=",
        dtype=np.float32,
    )
    matrix = sparse.csr_matrix(dummy_frame.to_numpy(dtype=np.float32))
    return matrix, list(dummy_frame.columns)


def build_report_dataset(config: ModelingConfig) -> ReportDataset:
    report_usecols = [
        "REPORT_ID",
        "DATRECEIVED",
        "REPORT_TYPE_ENG",
        "GENDER_ENG",
        "AGE_Y",
        "WEIGHT",
        "HEIGHT",
        "SERIOUSNESS_ENG",
        "REPORTER_TYPE_ENG",
        "SOURCE_ENG",
    ]
    reports = _read_table(config.data_dir / "reports.txt", REPORT_COLUMNS, usecols=report_usecols)
    reports = reports[reports["SERIOUSNESS_ENG"].isin(["Serious", "Not Serious"])].copy()
    reports["target"] = (reports["SERIOUSNESS_ENG"] == "Serious").astype(np.int8)
    reports = _sample_reports(reports, config.max_reports, config.random_state) if config.max_reports else reports

    report_ids = reports["REPORT_ID"].astype(int).tolist()

    for column in PATIENT_NUMERIC_COLS:
        reports[column] = pd.to_numeric(reports[column], errors="coerce")

    for column in CATEGORICAL_COLS:
        reports[column] = reports[column].fillna("Unknown").astype(str)

    report_drug = _filter_large_table(
        config.data_dir / "report_drug.txt",
        REPORT_DRUG_COLUMNS,
        report_ids,
        usecols=["REPORT_DRUG_ID", "REPORT_ID", "DRUG_PRODUCT_ID", "DRUGINVOLV_ENG"],
        chunksize=config.chunksize,
    )
    report_drug["DRUGINVOLV_ENG"] = report_drug["DRUGINVOLV_ENG"].fillna("Unknown")

    drug_features = (
        report_drug.assign(
            is_suspect=report_drug["DRUGINVOLV_ENG"].eq("Suspect").astype(np.int16),
            is_concomitant=report_drug["DRUGINVOLV_ENG"].eq("Concomitant").astype(np.int16),
            is_interacting=report_drug["DRUGINVOLV_ENG"].eq("Interacting").astype(np.int16),
        )
        .groupby("REPORT_ID")
        .agg(
            drug_count=("REPORT_DRUG_ID", "size"),
            unique_drug_count=("DRUG_PRODUCT_ID", "nunique"),
            suspect_drug_count=("is_suspect", "sum"),
            concomitant_drug_count=("is_concomitant", "sum"),
            interacting_drug_count=("is_interacting", "sum"),
        )
        .reset_index()
    )

    reactions = _filter_large_table(
        config.data_dir / "reactions.txt",
        REACTION_COLUMNS,
        report_ids,
        usecols=["REACTION_ID", "REPORT_ID", "PT_NAME_ENG", "SOC_NAME_ENG"],
        chunksize=config.chunksize,
    )
    reaction_features = (
        reactions.groupby("REPORT_ID")
        .agg(
            reaction_count=("REACTION_ID", "size"),
            unique_reaction_count=("PT_NAME_ENG", "nunique"),
            unique_soc_count=("SOC_NAME_ENG", "nunique"),
        )
        .reset_index()
    )

    indications = _filter_large_table(
        config.data_dir / "report_drug_indication.txt",
        INDICATION_COLUMNS,
        report_ids,
        usecols=["REPORT_DRUG_ID", "REPORT_ID", "INDICATION_NAME_ENG"],
        chunksize=config.chunksize,
    )
    indication_features = (
        indications.groupby("REPORT_ID")
        .agg(
            indication_count=("REPORT_DRUG_ID", "size"),
            unique_indication_count=("INDICATION_NAME_ENG", "nunique"),
        )
        .reset_index()
    )

    ingredients = _read_table(
        config.data_dir / "drug_product_ingredients.txt",
        INGREDIENT_COLUMNS,
        usecols=["DRUG_PRODUCT_ID", "ACTIVE_INGREDIENT_NAME"],
    )
    ingredient_rows = (
        report_drug[["REPORT_ID", "DRUG_PRODUCT_ID"]]
        .drop_duplicates()
        .merge(ingredients, on="DRUG_PRODUCT_ID", how="left")
        .dropna(subset=["ACTIVE_INGREDIENT_NAME"])
        .drop_duplicates()
    )
    ingredient_features = (
        ingredient_rows.groupby("REPORT_ID")
        .agg(active_ingredient_count=("ACTIVE_INGREDIENT_NAME", "nunique"))
        .reset_index()
    )

    frame = reports.merge(drug_features, on="REPORT_ID", how="left")
    frame = frame.merge(reaction_features, on="REPORT_ID", how="left")
    frame = frame.merge(indication_features, on="REPORT_ID", how="left")
    frame = frame.merge(ingredient_features, on="REPORT_ID", how="left")

    frame[COUNT_COLS] = frame[COUNT_COLS].fillna(0).astype(np.float32)

    categorical_matrix, categorical_names = _make_categorical_matrix(frame, CATEGORICAL_COLS)

    top_ingredients = (
        ingredient_rows["ACTIVE_INGREDIENT_NAME"]
        .value_counts()
        .head(config.top_ingredients)
        .index.tolist()
    )
    ingredient_matrix, ingredient_names = _make_indicator_matrix(
        ingredient_rows,
        frame["REPORT_ID"].tolist(),
        "ACTIVE_INGREDIENT_NAME",
        top_ingredients,
        prefix="ingredient",
    )

    top_reactions = (
        reactions["PT_NAME_ENG"].value_counts().head(config.top_reactions).index.tolist()
    )
    reaction_matrix, reaction_names = _make_indicator_matrix(
        reactions,
        frame["REPORT_ID"].tolist(),
        "PT_NAME_ENG",
        top_reactions,
        prefix="reaction",
    )

    top_indications = (
        indications["INDICATION_NAME_ENG"].value_counts().head(config.top_indications).index.tolist()
    )
    indication_matrix, indication_names = _make_indicator_matrix(
        indications,
        frame["REPORT_ID"].tolist(),
        "INDICATION_NAME_ENG",
        top_indications,
        prefix="indication",
    )

    fixed_binary_matrix = sparse.hstack(
        [categorical_matrix, ingredient_matrix, reaction_matrix, indication_matrix],
        format="csr",
        dtype=np.float32,
    )
    fixed_binary_feature_names = (
        categorical_names + ingredient_names + reaction_names + indication_names
    )

    return ReportDataset(
        frame=frame.reset_index(drop=True),
        y=frame["target"].to_numpy(dtype=np.int8),
        fixed_binary_matrix=fixed_binary_matrix,
        fixed_binary_feature_names=fixed_binary_feature_names,
        patient_numeric_cols=list(PATIENT_NUMERIC_COLS),
        count_cols=list(COUNT_COLS),
    )


def build_data_split(y: np.ndarray, config: ModelingConfig) -> DataSplit:
    idx = np.arange(len(y))
    train_val_idx, test_idx = train_test_split(
        idx,
        test_size=config.test_size,
        stratify=y,
        random_state=config.random_state,
    )
    adjusted_val_size = config.val_size / (1.0 - config.test_size)
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=adjusted_val_size,
        stratify=y[train_val_idx],
        random_state=config.random_state,
    )
    return DataSplit(
        train_idx=np.sort(train_idx),
        val_idx=np.sort(val_idx),
        test_idx=np.sort(test_idx),
    )


def _bucketize_frame(patient_frame: pd.DataFrame, count_frame: pd.DataFrame) -> tuple[sparse.csr_matrix, list[str]]:
    bucket_frame = pd.DataFrame(index=patient_frame.index)

    if "AGE_Y" in patient_frame.columns:
        bucket_frame["AGE_BUCKET"] = pd.cut(
            patient_frame["AGE_Y"],
            bins=[-np.inf, 18, 40, 65, np.inf],
            labels=["<=18", "19-40", "41-65", ">65"],
        ).astype("object").fillna("Unknown")
    if "WEIGHT" in patient_frame.columns:
        bucket_frame["WEIGHT_BUCKET"] = pd.cut(
            patient_frame["WEIGHT"],
            bins=[-np.inf, 50, 75, 100, np.inf],
            labels=["<=50", "51-75", "76-100", ">100"],
        ).astype("object").fillna("Unknown")
    if "HEIGHT" in patient_frame.columns:
        bucket_frame["HEIGHT_BUCKET"] = pd.cut(
            patient_frame["HEIGHT"],
            bins=[-np.inf, 150, 170, 190, np.inf],
            labels=["<=150", "151-170", "171-190", ">190"],
        ).astype("object").fillna("Unknown")

    bucket_specs = {
        "drug_count": ([-0.1, 0.5, 1.5, 3.5, np.inf], ["0", "1", "2-3", "4+"]),
        "unique_drug_count": ([-0.1, 0.5, 1.5, 3.5, np.inf], ["0", "1", "2-3", "4+"]),
        "suspect_drug_count": ([-0.1, 0.5, 1.5, np.inf], ["0", "1", "2+"]),
        "concomitant_drug_count": ([-0.1, 0.5, 1.5, np.inf], ["0", "1", "2+"]),
        "interacting_drug_count": ([-0.1, 0.5, np.inf], ["0", "1+"]),
        "reaction_count": ([-0.1, 0.5, 1.5, 3.5, 5.5, np.inf], ["0", "1", "2-3", "4-5", "6+"]),
        "unique_reaction_count": ([-0.1, 0.5, 1.5, 3.5, 5.5, np.inf], ["0", "1", "2-3", "4-5", "6+"]),
        "unique_soc_count": ([-0.1, 0.5, 1.5, 3.5, np.inf], ["0", "1", "2-3", "4+"]),
        "indication_count": ([-0.1, 0.5, 1.5, 3.5, np.inf], ["0", "1", "2-3", "4+"]),
        "unique_indication_count": ([-0.1, 0.5, 1.5, 3.5, np.inf], ["0", "1", "2-3", "4+"]),
        "active_ingredient_count": ([-0.1, 0.5, 1.5, 3.5, 6.5, np.inf], ["0", "1", "2-3", "4-6", "7+"]),
    }

    for column, (bins, labels) in bucket_specs.items():
        bucket_frame[f"{column}_BUCKET"] = pd.cut(
            count_frame[column],
            bins=bins,
            labels=labels,
        ).astype("object")

    dummy_frame = pd.get_dummies(
        bucket_frame.fillna("Unknown"),
        prefix=bucket_frame.columns,
        prefix_sep="=",
        dtype=np.float32,
    )
    matrix = sparse.csr_matrix(dummy_frame.to_numpy(dtype=np.float32))
    return matrix, list(dummy_frame.columns)


def build_matrix_bundle(
    dataset: ReportDataset,
    split: DataSplit,
    strategy: str,
) -> MatrixBundle:
    strategy = strategy.lower()
    if strategy not in {"mean", "knn", "drop"}:
        raise ValueError(f"Unsupported missing-data strategy: {strategy}")

    patient_frame = dataset.frame[dataset.patient_numeric_cols].copy()
    count_frame = dataset.frame[dataset.count_cols].fillna(0.0).astype(np.float32)

    patient_columns = list(dataset.patient_numeric_cols)
    if strategy == "drop":
        patient_columns = [column for column in patient_columns if column == "AGE_Y"]

    imputed_patient = pd.DataFrame(index=dataset.frame.index)
    if patient_columns:
        raw_patient = patient_frame[patient_columns]
        if strategy == "knn":
            imputer = KNNImputer(n_neighbors=5)
        else:
            imputer = SimpleImputer(strategy="mean")

        imputer.fit(raw_patient.iloc[split.train_idx])
        transformed_patient = imputer.transform(raw_patient)
        imputed_patient = pd.DataFrame(
            transformed_patient,
            columns=patient_columns,
            index=dataset.frame.index,
        )

    dense_frame = pd.concat([imputed_patient, count_frame], axis=1).astype(np.float32)

    scaler = MaxAbsScaler()
    dense_train = sparse.csr_matrix(scaler.fit_transform(dense_frame.iloc[split.train_idx]))
    dense_val = sparse.csr_matrix(scaler.transform(dense_frame.iloc[split.val_idx]))
    dense_test = sparse.csr_matrix(scaler.transform(dense_frame.iloc[split.test_idx]))

    feature_names = dataset.fixed_binary_feature_names + list(dense_frame.columns)

    X_train = sparse.hstack(
        [dataset.fixed_binary_matrix[split.train_idx], dense_train],
        format="csr",
        dtype=np.float32,
    )
    X_val = sparse.hstack(
        [dataset.fixed_binary_matrix[split.val_idx], dense_val],
        format="csr",
        dtype=np.float32,
    )
    X_test = sparse.hstack(
        [dataset.fixed_binary_matrix[split.test_idx], dense_test],
        format="csr",
        dtype=np.float32,
    )

    bucket_matrix, bucket_names = _bucketize_frame(imputed_patient, count_frame)
    binary_feature_names = dataset.fixed_binary_feature_names + bucket_names

    X_train_binary = sparse.hstack(
        [dataset.fixed_binary_matrix[split.train_idx], bucket_matrix[split.train_idx]],
        format="csr",
        dtype=np.float32,
    )
    X_val_binary = sparse.hstack(
        [dataset.fixed_binary_matrix[split.val_idx], bucket_matrix[split.val_idx]],
        format="csr",
        dtype=np.float32,
    )
    X_test_binary = sparse.hstack(
        [dataset.fixed_binary_matrix[split.test_idx], bucket_matrix[split.test_idx]],
        format="csr",
        dtype=np.float32,
    )

    return MatrixBundle(
        strategy=strategy,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        X_train_binary=X_train_binary,
        X_val_binary=X_val_binary,
        X_test_binary=X_test_binary,
        y_train=dataset.y[split.train_idx],
        y_val=dataset.y[split.val_idx],
        y_test=dataset.y[split.test_idx],
        feature_names=feature_names,
        binary_feature_names=binary_feature_names,
    )


def _accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean())


def fit_baseline_models(
    bundle: MatrixBundle,
    *,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, object]]:
    models: dict[str, object] = {
        "logistic_regression": LogisticRegression(
            max_iter=1_000,
            solver="saga",
            random_state=random_state,
        ),
        "naive_bayes": ComplementNB(alpha=1.0),
    }
    results: list[dict[str, object]] = []

    for model_name, model in models.items():
        model.fit(bundle.X_train, bundle.y_train)

        for split_name, features, labels in [
            ("train", bundle.X_train, bundle.y_train),
            ("validation", bundle.X_val, bundle.y_val),
            ("test", bundle.X_test, bundle.y_test),
        ]:
            predictions = model.predict(features)
            accuracy = _accuracy(labels, predictions)
            results.append(
                {
                    "model": model_name,
                    "split": split_name,
                    "accuracy": accuracy,
                    "error_rate": 1.0 - accuracy,
                }
            )

    return pd.DataFrame(results), models


def evaluate_missing_strategies(
    dataset: ReportDataset,
    split: DataSplit,
    *,
    strategies: Sequence[str] = ("mean", "knn", "drop"),
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, MatrixBundle], dict[str, dict[str, object]]]:
    result_frames: list[pd.DataFrame] = []
    bundles: dict[str, MatrixBundle] = {}
    trained_models: dict[str, dict[str, object]] = {}

    for strategy in strategies:
        bundle = build_matrix_bundle(dataset, split, strategy)
        baseline_results, models = fit_baseline_models(bundle, random_state=random_state)
        baseline_results.insert(0, "strategy", strategy)
        result_frames.append(baseline_results)
        bundles[strategy] = bundle
        trained_models[strategy] = models

    all_results = pd.concat(result_frames, ignore_index=True)
    return all_results, bundles, trained_models


class BernoulliMixtureEM:
    def __init__(
        self,
        n_components: int,
        *,
        max_iter: int = 20,
        tol: float = 1e-4,
        smoothing: float = 1.0,
        batch_size: int = 25_000,
        random_state: int = 42,
        verbose: bool = True,
    ) -> None:
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.smoothing = smoothing
        self.batch_size = batch_size
        self.random_state = random_state
        self.verbose = verbose
        self.eps = 1e-6

    def _ensure_binary(self, X: sparse.spmatrix) -> sparse.csr_matrix:
        X = sparse.csr_matrix(X, dtype=np.float64)
        if X.nnz:
            X.data = np.ones_like(X.data, dtype=np.float64)
        return X

    def _initialize(self, X: sparse.csr_matrix) -> None:
        rng = np.random.default_rng(self.random_state)
        row_idx = rng.choice(
            X.shape[0],
            size=self.n_components,
            replace=X.shape[0] < self.n_components,
        )
        seeds = X[row_idx].toarray()
        self.feature_probs_ = np.clip(0.1 + 0.8 * seeds, self.eps, 1.0 - self.eps)
        self.weights_ = np.full(self.n_components, 1.0 / self.n_components, dtype=np.float64)

    def _estimate_log_prob(self, X: sparse.csr_matrix) -> np.ndarray:
        log_odds = np.log(self.feature_probs_) - np.log1p(-self.feature_probs_)
        base_log_prob = np.log1p(-self.feature_probs_).sum(axis=1)
        return (X @ log_odds.T) + base_log_prob[None, :] + np.log(self.weights_)[None, :]

    def fit(self, X: sparse.spmatrix) -> "BernoulliMixtureEM":
        X = self._ensure_binary(X)
        n_rows, n_features = X.shape
        self._initialize(X)

        self.history_: list[float] = []
        self.converged_ = False

        for iteration in range(self.max_iter):
            nk = np.zeros(self.n_components, dtype=np.float64)
            weighted_sum = np.zeros((self.n_components, n_features), dtype=np.float64)
            total_log_likelihood = 0.0

            for start in range(0, n_rows, self.batch_size):
                stop = min(start + self.batch_size, n_rows)
                X_batch = X[start:stop]
                batch_log_prob = self._estimate_log_prob(X_batch)
                log_norm = logsumexp(batch_log_prob, axis=1)
                responsibilities = np.exp(batch_log_prob - log_norm[:, None])

                nk += responsibilities.sum(axis=0)
                weighted_sum += responsibilities.T @ X_batch
                total_log_likelihood += float(log_norm.sum())

            self.weights_ = np.clip(nk / nk.sum(), self.eps, 1.0)
            self.weights_ /= self.weights_.sum()
            self.feature_probs_ = np.clip(
                (weighted_sum + self.smoothing) / (nk[:, None] + 2.0 * self.smoothing),
                self.eps,
                1.0 - self.eps,
            )

            average_log_likelihood = total_log_likelihood / n_rows
            self.history_.append(average_log_likelihood)

            if self.verbose:
                print(
                    f"EM iter {iteration + 1:02d} | avg log-likelihood = "
                    f"{average_log_likelihood:.6f}"
                )

            if len(self.history_) > 1 and abs(self.history_[-1] - self.history_[-2]) < self.tol:
                self.converged_ = True
                break

        self.n_iter_ = len(self.history_)
        return self

    def transform(self, X: sparse.spmatrix) -> np.ndarray:
        X = self._ensure_binary(X)
        blocks: list[np.ndarray] = []
        for start in range(0, X.shape[0], self.batch_size):
            stop = min(start + self.batch_size, X.shape[0])
            batch_log_prob = self._estimate_log_prob(X[start:stop])
            batch_log_prob -= logsumexp(batch_log_prob, axis=1, keepdims=True)
            blocks.append(np.exp(batch_log_prob))
        return np.vstack(blocks)

    def score(self, X: sparse.spmatrix) -> float:
        X = self._ensure_binary(X)
        total_log_likelihood = 0.0
        for start in range(0, X.shape[0], self.batch_size):
            stop = min(start + self.batch_size, X.shape[0])
            batch_log_prob = self._estimate_log_prob(X[start:stop])
            total_log_likelihood += float(logsumexp(batch_log_prob, axis=1).sum())
        return total_log_likelihood / X.shape[0]


def run_latent_grid_search(
    bundle: MatrixBundle,
    component_grid: Sequence[int],
    *,
    max_iter: int = 20,
    batch_size: int = 25_000,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[int, dict[str, object]], int]:
    results: list[dict[str, float]] = []
    artifacts: dict[int, dict[str, object]] = {}

    for n_components in component_grid:
        mixture = BernoulliMixtureEM(
            n_components=n_components,
            max_iter=max_iter,
            batch_size=batch_size,
            random_state=random_state,
        )
        mixture.fit(bundle.X_train_binary)

        latent_train = mixture.transform(bundle.X_train_binary)
        latent_val = mixture.transform(bundle.X_val_binary)
        latent_test = mixture.transform(bundle.X_test_binary)

        latent_classifier = LogisticRegression(
            max_iter=1_000,
            random_state=random_state,
        )
        latent_classifier.fit(latent_train, bundle.y_train)

        validation_predictions = latent_classifier.predict(latent_val)
        test_predictions = latent_classifier.predict(latent_test)

        result_row = {
            "n_components": int(n_components),
            "train_log_likelihood": mixture.score(bundle.X_train_binary),
            "validation_log_likelihood": mixture.score(bundle.X_val_binary),
            "test_log_likelihood": mixture.score(bundle.X_test_binary),
            "validation_accuracy": _accuracy(bundle.y_val, validation_predictions),
            "test_accuracy": _accuracy(bundle.y_test, test_predictions),
        }
        results.append(result_row)
        artifacts[n_components] = {
            "mixture": mixture,
            "latent_classifier": latent_classifier,
            "latent_train": latent_train,
            "latent_val": latent_val,
            "latent_test": latent_test,
        }

    result_frame = pd.DataFrame(results).sort_values(
        ["validation_accuracy", "validation_log_likelihood"],
        ascending=[False, False],
    ).reset_index(drop=True)
    best_k = int(result_frame.iloc[0]["n_components"])
    return result_frame, artifacts, best_k


def top_component_features(
    mixture: BernoulliMixtureEM,
    feature_names: Sequence[str],
    *,
    top_n: int = 10,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for component_idx in range(mixture.n_components):
        top_idx = np.argsort(mixture.feature_probs_[component_idx])[::-1][:top_n]
        for rank, feature_idx in enumerate(top_idx, start=1):
            rows.append(
                {
                    "component": component_idx,
                    "rank": rank,
                    "feature": feature_names[feature_idx],
                    "probability": float(mixture.feature_probs_[component_idx, feature_idx]),
                }
            )

    return pd.DataFrame(rows)
