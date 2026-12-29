import pytest
import torch

from sprig.models import AnchorNet, GatedSprig, NoMessageSprig, RandomSprig, SparseSprig, TopKSprig
from sprig.normalizers import NORMALIZERS, entmax15, sparsemax

B, R, G, D = 4, 3, 12, 16


@pytest.fixture
def inputs():
    torch.manual_seed(0)
    return torch.randn(B, R, D), torch.randn(B, G, 2)


@pytest.mark.parametrize("name", NORMALIZERS)
def test_normalizers_return_a_distribution_along_dim(name):
    scores = torch.randn(5, 7, 9, dtype=torch.float64)
    for dim in (-1, 1):
        weights = NORMALIZERS[name](scores, dim=dim)
        assert (weights >= 0).all()
        torch.testing.assert_close(weights.sum(dim), torch.ones_like(weights.sum(dim)))


def test_sparse_normalizers_exclude_low_scores():
    scores = torch.tensor([3.0, 2.5, -4.0])
    torch.testing.assert_close(sparsemax(scores), torch.tensor([0.75, 0.25, 0.0]))
    assert (entmax15(scores)[:2] > 0).all() and entmax15(scores)[2] == 0


@pytest.mark.parametrize("dim", [-1, 1])
def test_entmax_solves_its_definition(dim):
    """The weights are max(s / 2 - tau, 0)^2 for the threshold tau at which they add up to one."""
    scores = torch.randn(50, 116, 30, dtype=torch.float64)
    low, high = scores.amax(dim, keepdim=True) / 2 - 1, scores.amax(dim, keepdim=True) / 2
    for _ in range(60):
        tau = (low + high) / 2
        too_low = ((scores / 2 - tau).clamp(min=0) ** 2).sum(dim, keepdim=True) > 1
        low, high = torch.where(too_low, tau, low), torch.where(too_low, high, tau)
    torch.testing.assert_close(entmax15(scores, dim), (scores / 2 - low).clamp(min=0) ** 2)


@pytest.mark.parametrize("name", ["entmax15", "sparsemax"])
def test_gradients_of_sparse_normalizers(name):
    scores = torch.randn(3, 6, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(NORMALIZERS[name], scores)


def test_top_k_keeps_the_k_highest_scores_of_every_patient_and_region(inputs):
    model = TopKSprig(num_genes=G, k=5, mri_dim=D).eval()
    _, details = model(*inputs, return_details=True)
    selected, scores = details["selected"], details["score"]
    assert (selected.sum(-1) == 5).all()
    lowest_selected = scores.masked_fill(~selected, float("inf")).amin(-1)
    highest_excluded = scores.masked_fill(selected, -float("inf")).amax(-1)
    assert (lowest_selected >= highest_excluded).all()
    assert (details["weight"][~selected] == 0).all()
    torch.testing.assert_close(details["weight"].sum(-1), torch.ones(B, R))


def test_genes_outside_every_support_receive_no_message(inputs):
    model = TopKSprig(num_genes=G, k=2, mri_dim=D).eval()
    regions, genes = model.encode(*inputs)
    interaction = model.interact(model.compatibility(regions, genes), regions, genes)
    unselected = ~interaction.details["selected"].any(1)
    assert unselected.any()
    assert (interaction.gene_to_region[unselected] == 0).all()


def test_k_equal_to_all_genes_is_dense_attention(inputs):
    torch.manual_seed(1)
    every = TopKSprig(num_genes=G, k=None, mri_dim=D).eval()
    dense = SparseSprig(num_genes=G, method="softmax", mri_dim=D).eval()
    dense.load_state_dict(every.state_dict())
    torch.testing.assert_close(every(*inputs), dense(*inputs))


def test_random_selection_does_not_follow_the_scores(inputs):
    model = RandomSprig(num_genes=G, k=5, mri_dim=D).eval()
    first, second = (model(*inputs, return_details=True)[1] for _ in range(2))
    assert (first["selected"].sum(-1) == 5).all() and (second["selected"].sum(-1) == 5).all()
    assert torch.equal(first["score"], second["score"])
    assert not torch.equal(first["selected"], second["selected"])


def test_variants_with_the_same_seed_start_from_the_same_weights():
    states = []
    for build in (lambda: TopKSprig(G, k=5, mri_dim=D), lambda: NoMessageSprig(G, mri_dim=D)):
        torch.manual_seed(3)
        states.append(build().state_dict())
    assert states[0].keys() == states[1].keys()
    assert all(torch.equal(states[0][name], states[1][name]) for name in states[0])


def test_number_of_parameters_reported_in_the_paper():
    def count(model):
        return sum(p.numel() for p in model.parameters())

    assert count(TopKSprig(num_genes=116, k=5)) == 178_528
    assert count(GatedSprig(num_genes=116)) == 186_849


@pytest.mark.parametrize(
    "model",
    [
        TopKSprig(G, k=5, mri_dim=D),
        SparseSprig(G, method="entmax15", mri_dim=D),
        GatedSprig(G, mri_dim=D),
        RandomSprig(G, k=5, mri_dim=D),
        NoMessageSprig(G, mri_dim=D),
        AnchorNet(G, "anchor", mri_dim=D),
        AnchorNet(G, "A", mri_dim=D),
        AnchorNet(G, "B", mri_dim=D),
    ],
    ids=lambda model: f"{type(model).__name__}{getattr(model, 'readout', '')}",
)
def test_models_return_two_finite_logits_and_can_be_trained(model, inputs):
    logits = model(*inputs)
    assert logits.shape == (B, 2)
    logits.square().sum().backward()
    assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)
