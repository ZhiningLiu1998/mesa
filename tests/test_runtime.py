import random

import numpy as np
import pytest
import torch
from sklearn.datasets import make_classification
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from arguments import parser
from environment import Ensemble
from mesa import Mesa


@pytest.fixture
def data():
    X, y = make_classification(
        n_samples=240, n_features=6, n_informative=4, n_redundant=0,
        weights=[0.8, 0.2], class_sep=0.7, random_state=42,
    )
    train, valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=7,
    )
    return train, y_train, valid, y_valid


@pytest.fixture
def args():
    arguments = parser.parse_args([])
    arguments.update_steps = 2
    arguments.start_steps = 0
    arguments.batch_size = 2
    arguments.hidden_size = 16
    arguments.max_estimators = 3
    arguments.meta_verbose = 0
    arguments.seed = 7
    arguments.random_state = 7
    arguments.cuda = False
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    return arguments


def make_mesa(args):
    return Mesa(args, DecisionTreeClassifier(max_depth=2, random_state=7), 3)


def test_prediction_requires_ensemble_fit(args, data):
    model = make_mesa(args)
    X_train, y_train, X_valid, y_valid = data
    with pytest.raises(NotFittedError, match=r"fit\(\.\.\.\).*meta_fit"):
        model.predict_proba(X_valid)
    model.meta_fit(*data)
    with pytest.raises(NotFittedError):
        model.predict(X_valid)
    model.fit(*data)
    probabilities = model.predict_proba(X_valid)
    assert probabilities.shape == (len(y_valid), 2)
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    assert len(model.estimators_) == 3


@pytest.mark.parametrize(
    "policy, entropy", [("Gaussian", False), ("Gaussian", True), ("Deterministic", False)]
)
def test_meta_training_updates_policy_and_critic(args, data, policy, entropy):
    args.policy = policy
    args.automatic_entropy_tuning = entropy
    model = make_mesa(args)
    networks = (model.meta_sampler.policy, model.meta_sampler.critic)
    before = [[p.detach().clone() for p in network.parameters()] for network in networks]
    model.meta_fit(*data)
    for network, previous in zip(networks, before):
        assert all(torch.isfinite(p).all() for p in network.parameters())
        assert any(not torch.equal(old, new) for old, new in zip(previous, network.parameters()))


def test_terminal_transition_does_not_bootstrap(args, monkeypatch):
    args.gamma = 0.5
    args.alpha = 0.0
    args.target_update_interval = 100
    sampler = make_mesa(args).meta_sampler
    targets = []
    original_loss = torch.nn.functional.mse_loss

    def record_loss(prediction, target):
        targets.append(target.detach().clone())
        return original_loss(prediction, target)

    def fixed_target(state, action):
        value = torch.full((len(state), 1), 2.0)
        return value, value

    class Memory:
        def sample(self, batch_size):
            states = np.zeros((2, 2 * args.num_bins))
            return states, np.zeros((2, 1)), np.ones(2), states, np.array([0.0, 1.0])

    monkeypatch.setattr(torch.nn.functional, "mse_loss", record_loss)
    monkeypatch.setattr(sampler.critic_target, "forward", fixed_target)
    sampler.update_parameters(Memory(), batch_size=2, updates=1)
    assert len(targets) == 2
    for target in targets:
        torch.testing.assert_close(target, torch.tensor([[2.0], [1.0]]))


def test_meta_sampler_receives_the_current_environment_state(args, data, monkeypatch):
    model = make_mesa(args)
    observed_states, next_states = [], []
    original_action = model.meta_sampler.select_action
    original_step = model.env.step

    def record_action(state, **kwargs):
        observed_states.append(state.copy())
        return original_action(state, **kwargs)

    def record_step(action):
        result = original_step(action)
        next_states.append(result[0].copy())
        return result

    monkeypatch.setattr(model.meta_sampler, "select_action", record_action)
    monkeypatch.setattr(model.env, "step", record_step)
    model.meta_fit(*data)
    assert len(observed_states) == 2
    assert not np.array_equal(observed_states[0], next_states[0])
    np.testing.assert_array_equal(observed_states[1], next_states[0])


def test_multiple_updates_use_consecutive_update_numbers(args, data, monkeypatch):
    args.updates_per_step = 2
    model = make_mesa(args)
    updates = []
    original = model.meta_sampler.update_parameters

    def record_update(memory, batch_size, update_number):
        updates.append(update_number)
        return original(memory, batch_size, update_number)

    monkeypatch.setattr(model.meta_sampler, "update_parameters", record_update)
    model.meta_fit(*data)
    assert updates == [0, 1, 2, 3]


@pytest.mark.parametrize("include_test", [False, True])
def test_meta_training_verbose_with_optional_test_set(args, data, capsys, include_test):
    args.meta_verbose = 1
    model = make_mesa(args)
    extra = data[2:] if include_test else ()
    model.meta_fit(*data, *extra)
    output = capsys.readouterr().out
    assert "valid" in output
    assert ("| test" in output) == include_test


def test_saved_sampler_loads_on_cpu(args, data, tmp_path):
    model = make_mesa(args)
    model.meta_fit(*data)
    actor, critic = str(tmp_path / "actor.pt"), str(tmp_path / "critic.pt")
    model.meta_sampler.save_model(actor, critic)
    restored = make_mesa(args)
    restored.meta_sampler.load_model(actor, critic)
    state = np.linspace(0, 1, 2 * args.num_bins)
    np.testing.assert_array_equal(
        model.meta_sampler.select_action(state, eval=True),
        restored.meta_sampler.select_action(state, eval=True),
    )
    for original, loaded in zip(
        model.meta_sampler.critic.parameters(), restored.meta_sampler.critic.parameters()
    ):
        assert torch.equal(original, loaded)


def test_invalid_base_estimator():
    with pytest.raises(TypeError, match="not a sklearn classifier"):
        Ensemble(object())


@pytest.mark.parametrize(
    "name", [
        "SMOTEBoost", "RAMOBoost", "RUSBoost", "SMOTEBagging",
        "UnderBagging", "BalanceCascade", "SelfPacedEnsemble",
    ],
)
def test_research_ensemble_baselines(name, data):
    from baselines import canonical_ensemble

    np.random.seed(7)
    model = getattr(canonical_ensemble, name)(
        base_estimator=DecisionTreeClassifier(max_depth=2, random_state=7),
        n_estimators=3, random_state=7,
    )
    model.fit(*data[:2])
    probabilities = model.predict_proba(data[2])
    assert probabilities.shape == (len(data[3]), 2)
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)


@pytest.mark.parametrize(
    "method", [
        "RUS", "CNN", "ENN", "NCR", "Tomek", "ALLKNN", "OSS", "NM", "CC",
        "ROS", "SMOTE", "ADASYN", "BorderSMOTE", "SMOTEENN", "SMOTETomek", "ORG",
    ],
)
def test_research_resampling_baselines(method, data):
    from baselines.canonical_resampling import Resample_classifier

    np.random.seed(7)
    model = Resample_classifier(
        base_estimator=DecisionTreeClassifier(max_depth=2, random_state=7),
        resample_by=method,
    )
    model.fit(*data[:2])
    probabilities = model.predict_proba(data[2])
    assert probabilities.shape == (len(data[3]), 2)
    assert np.isfinite(probabilities).all()


def test_invalid_resampling_method(data):
    from baselines.canonical_resampling import Error, Resample_classifier

    with pytest.raises(Error, match="Unexpected"):
        Resample_classifier(resample_by="unknown").fit(*data[:2])
