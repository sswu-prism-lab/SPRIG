import dataclasses

import numpy as np
import pandas as pd

from sprig.analysis.genes import audit_genomic_features
from sprig.data import FoldStatistics, RegionGeneDataset
from sprig.splits import cross_validation


def test_target_leakage_and_summaries_are_not_genomic_features(cohort):
    assert cohort.genes == [*(f"G{g}" for g in range(1, 11)), "G0_x", "G0_y"]


def test_copy_number_and_mutation_status_of_a_gene_are_two_features(data_files):
    audit = audit_genomic_features(pd.read_csv(data_files[0])).set_index("feature")
    assert audit.loc[["G0_x", "G0_y"], "gene"].tolist() == ["G0", "G0"]
    assert audit.loc[["G0_x", "G0_y"], "kind"].tolist() == ["copy_number", "mutation"]


def test_splits_are_disjoint_complete_and_repeatable(cohort):
    tested = []
    for split, again in zip(cross_validation(cohort.labels, 2026), cross_validation(cohort.labels, 2026)):
        parts = np.concatenate([split.fit, split.validation, split.test])
        assert sorted(parts) == list(range(len(cohort)))
        assert np.array_equal(split.fit, again.fit)
        tested.extend(split.test)
    assert sorted(tested) == list(range(len(cohort)))


def test_statistics_ignore_validation_and_test_patients(cohort):
    split = next(cross_validation(cohort.labels, 2026))
    held_out = np.concatenate([split.validation, split.test])
    changed = dataclasses.replace(cohort, mri=cohort.mri.copy(), genomic=cohort.genomic.copy())
    changed.mri[held_out] += 100
    changed.genomic[held_out] += 100
    before, after = FoldStatistics.fit(cohort, split.fit), FoldStatistics.fit(changed, split.fit)
    for field in dataclasses.fields(FoldStatistics):
        assert np.array_equal(getattr(before, field.name), getattr(after, field.name))


def test_gene_token_holds_standardized_value_and_cohort_mean(cohort):
    fit = np.arange(30)
    stats = FoldStatistics.fit(cohort, fit)
    dataset = RegionGeneDataset(cohort, fit, stats)
    assert dataset[0]["mri"].shape == (3, 16)
    assert dataset[0]["gene"].shape == (12, 2)
    np.testing.assert_allclose(dataset.gene[..., 0].mean(0), 0, atol=1e-5)
    np.testing.assert_allclose(dataset.gene[5, :, 1], cohort.genomic[fit].mean(0), rtol=1e-6)
