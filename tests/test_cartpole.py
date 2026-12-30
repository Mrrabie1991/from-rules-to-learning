import numpy as np
import pytest
import torch

from rules_to_learning.cartpole.agent import (
    DoubleDQNAgent,
    QNetwork,
    ReplayMemory,
    load_network,
    save_network,
)
from rules_to_learning.cartpole.config import DEFAULT_MODEL, EnvSettings, TrainSettings
from rules_to_learning.cartpole.environment import FALL_PENALTY, CartPole
from rules_to_learning.cartpole.evaluation import evaluate, random_policy, simple_rule
from rules_to_learning.cartpole.training import train


def test_no_push_leaves_the_cart_almost_still():
    env = CartPole(seed=0)
    pushed = CartPole(seed=0)
    start = env.reset()
    pushed.reset()
    coasting, *_ = env.step(None)
    moving, *_ = pushed.step(0)
    assert abs(coasting[1] - start[1]) < 0.02
    assert moving[1] - start[1] < -0.15


def test_push_works_normally_after_a_step_without_push():
    env = CartPole(seed=0)
    env.reset()
    before, *_ = env.step(None)
    after, *_ = env.step(1)
    assert after[1] - before[1] > 0.15


def test_step_limit_above_500_is_respected():
    env = CartPole(EnvSettings(max_steps=700, angle_limit_deg=45, distance_limit=1e9), seed=0)
    network = load_network(DEFAULT_MODEL)
    state = env.reset()
    fallen = timed_out = False
    while not (fallen or timed_out):
        state, _, fallen, timed_out = env.step(network.best_action(state))
    assert timed_out
    assert env.steps == 700


def test_fall_is_penalised_and_ends_the_episode():
    env = CartPole(seed=0)
    env.reset()
    fallen = timed_out = False
    while not (fallen or timed_out):
        _, reward, fallen, timed_out = env.step(1)
    assert fallen
    assert reward == FALL_PENALTY


def test_episodes_are_different_but_reproducible():
    first, second = CartPole(seed=5), CartPole(seed=5)
    starts = [first.reset(), first.reset()]
    assert not np.allclose(starts[0], starts[1])
    np.testing.assert_array_equal(starts, [second.reset(), second.reset()])


def test_replay_memory_overwrites_the_oldest_transition():
    memory = ReplayMemory(3, np.random.default_rng(0))
    for i in range(5):
        memory.add(np.zeros(4), i % 2, float(i), np.zeros(4), False)
    assert memory.size == 3
    assert sorted(memory.rewards) == [2.0, 3.0, 4.0]


def test_target_network_changes_only_on_schedule():
    agent = DoubleDQNAgent(TrainSettings(batch_size=4, target_update_steps=2))
    for _ in range(4):
        agent.memory.add(np.ones(4), 0, 1.0, np.ones(4), False)
    before = agent.target_network.net[0].weight.clone()
    agent.learn()
    assert torch.equal(before, agent.target_network.net[0].weight)
    agent.learn()
    assert torch.equal(agent.network.net[0].weight, agent.target_network.net[0].weight)


def test_model_survives_saving_and_loading(tmp_path):
    network = QNetwork()
    path = tmp_path / "models" / "agent.pt"
    save_network(network, path)
    state = torch.ones(1, 4)
    assert torch.equal(network(state), load_network(path)(state))


def test_loading_a_wrong_file_gives_a_clear_error(tmp_path):
    path = tmp_path / "broken.pt"
    path.write_text("not a model")
    with pytest.raises(ValueError, match="broken.pt"):
        load_network(path)


def test_stopping_immediately_still_returns_a_model():
    result = train(EnvSettings(), TrainSettings(episodes=5), should_stop=lambda: True)
    assert result.best_evaluation >= 0
    assert result.history == []


def test_short_training_records_history_and_callbacks():
    reports, states = [], []
    settings = TrainSettings(episodes=4, evaluate_every=2, evaluation_episodes=2)
    result = train(
        EnvSettings(max_steps=50),
        settings,
        on_step=lambda state, steps: states.append(steps),
        on_episode=reports.append,
    )
    assert [report.episode for report in reports] == [1, 2, 3, 4]
    assert [report.evaluation is not None for report in reports] == [False, True, False, True]
    assert result.history == reports
    assert states


def test_more_training_never_returns_a_worse_model_than_the_start():
    start = load_network(DEFAULT_MODEL)
    settings = TrainSettings(episodes=2, evaluate_every=1, evaluation_episodes=3)
    result = train(EnvSettings(max_steps=200), settings, start_from=start)
    assert result.best_evaluation == 200


def test_bundled_agent_beats_the_baselines():
    settings = EnvSettings(wind_probability=0.05)
    agent = evaluate(load_network(DEFAULT_MODEL).best_action, settings, 10, seed=3).mean()
    assert agent > 3 * evaluate(simple_rule, settings, 10, seed=3).mean()
    assert agent > 3 * evaluate(random_policy(), settings, 10, seed=3).mean()
