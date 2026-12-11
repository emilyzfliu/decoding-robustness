import copy
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel, Qwen2Config, Qwen2ForCausalLM

from pilot.analysis import effect, paired_interval, select_heads
from pilot.data import make_dataset
from pilot.heads import HeadAdapter, copying_scores
from pilot.storage import atomic_json, validate_resume


@pytest.fixture(params=["gpt2", "qwen2"])
def model(request):
    torch.manual_seed(2)
    if request.param == "gpt2":
        config = GPT2Config(n_layer=2, n_head=4, n_embd=32, vocab_size=41,
                            resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
        return GPT2LMHeadModel(config).eval()
    config = Qwen2Config(num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         hidden_size=32, intermediate_size=48, vocab_size=41, attention_dropout=0)
    return Qwen2ForCausalLM(config).eval()


def test_hook_identity_and_head_locality(model):
    adapter = HeadAdapter(model)
    ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    with torch.inference_mode(), adapter.capture() as original:
        baseline = model(ids).logits
    with torch.inference_mode(), adapter.intervene([(0, 1)], {(0, 1): original[0][:, 1]}):
        same = model(ids).logits
    torch.testing.assert_close(same, baseline, rtol=0, atol=0)
    with torch.inference_mode(), adapter.intervene([(0, 1)], {}), adapter.capture() as changed:
        modified = model(ids).logits
    assert torch.count_nonzero(changed[0][:, 1]) == 0
    torch.testing.assert_close(changed[0][:, [0, 2, 3]], original[0][:, [0, 2, 3]], rtol=0, atol=0)
    torch.testing.assert_close(modified[:, :-1], baseline[:, :-1], rtol=0, atol=0)
    assert not torch.equal(modified[:, -1], baseline[:, -1])
    assert all(not p._forward_pre_hooks for p in adapter.projections)


def test_hook_cleanup_on_exception(model):
    adapter = HeadAdapter(model)
    with pytest.raises(RuntimeError), adapter.capture(), adapter.intervene([(0, 0)], {}):
        raise RuntimeError("test cleanup")
    assert all(not p._forward_pre_hooks for p in adapter.projections)


def test_copying_matches_dense_formula(model):
    adapter = HeadAdapter(model)
    ids = torch.tensor([1, 2, 3, 4, 5])
    actual = copying_scores(adapter, ids, batch_size=2)
    for row in actual:
        v, o = adapter.ov_weights(row["layer"], row["head"])
        dense = v @ o
        logits = model.get_input_embeddings().weight[ids] @ dense @ model.get_output_embeddings().weight.T
        expected = (logits[torch.arange(len(ids)), ids] >= logits.topk(5).values[:, -1]).float().mean().item()
        assert row["copying_score"] == pytest.approx(expected)
        assert row["ov_norm"] == pytest.approx(torch.linalg.vector_norm(dense).item(), rel=1e-5)
    if adapter.kind == "qwen2":
        assert torch.equal(adapter.ov_weights(0, 0)[0], adapter.ov_weights(0, 1)[0])
        assert not torch.equal(adapter.ov_weights(0, 0)[1], adapter.ov_weights(0, 1)[1])


class ToyTokenizer:
    vocab_size = 1000
    all_special_ids = [0]
    def __init__(self):
        self.tokens = {}
    def encode(self, text, add_special_tokens=False):
        return [self.tokens.setdefault(word, len(self.tokens) + 1) for word in text.split()]


def test_dataset_preserves_answers_and_splits():
    config = dict(seed=42, discovery_examples=10, confirmation_examples=10,
                  max_length=128, noise_fraction=.3, perturbations=["token", "shuffle"])
    rows = make_dataset(ToyTokenizer(), config)
    assert rows == make_dataset(ToyTokenizer(), config)
    discovery = {r["clean_text"] for r in rows if r["split"] == "discovery"}
    confirmation = {r["clean_text"] for r in rows if r["split"] == "confirmation"}
    assert not discovery & confirmation
    for row in rows:
        assert len(row["clean_ids"]) == len(row["noisy_ids"])
        boundary = row["prefix_length"]
        assert row["clean_ids"][boundary:] == row["noisy_ids"][boundary:]
        assert row["clean_ids"] != row["noisy_ids"]
        if row["perturbation"] == "shuffle":
            assert sorted(row["clean_ids"][:boundary]) == sorted(row["noisy_ids"][:boundary])


def test_robustness_interaction_subtracts_clean_cost():
    row = dict(clean_margin=10, noisy_margin=8, zero_clean_margin=9, zero_noisy_margin=4)
    assert effect(row) == 3
    row.update(zero_clean_margin=8, zero_noisy_margin=6)
    assert effect(row) == 0
    ci = paired_interval([3, 3, 3])
    assert ci["low"] == ci["high"] == 3


def test_selection_matches_layers_without_reusing_heads():
    scores = [dict(layer=0, head=h, copying_score=1 if h == 0 else 0, ov_norm=h + 1) for h in range(4)]
    discovery = [dict(layer=0, head=h, recovery=h, clean_cost=h, noise_importance=0) for h in range(4)]
    selected = select_heads(scores, discovery, 1)
    assert selected["groups"]["copying"] == [(0, 0)]
    assert selected["groups"]["matched"] != [(0, 0)]
    assert selected["groups"]["recovery"] == [(0, 3)]


def test_resume_rejects_protocol_and_source_changes():
    old = dict(config={"seed": 2}, dataset_sha256="a", source_hashes={"a.py": "x"}, model_revision="m")
    validate_resume(old, {**old, "hardware": "different GPU"})
    for key in old:
        new = copy.deepcopy(old)
        new[key] = "changed"
        with pytest.raises(ValueError, match=key):
            validate_resume(old, new)


def test_atomic_json_does_not_leave_partial_success(tmp_path):
    path = tmp_path / "unit.json"
    atomic_json(path, {"score": 1})
    with pytest.raises(ValueError):
        atomic_json(path, {"score": float("nan")})
    assert path.read_text().strip() == '{\n  "score": 1\n}'
