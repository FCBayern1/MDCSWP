from gymnasium.envs.registration import register

register(
    id='LoadBalancingScaling-v0',
    entry_point='gym_cloudsimplus.envs:LoadBalancingEnv',
    max_episode_steps=1000,
)
