# import gymnasium as gym
# import social_gym

# env = gym.make('MinimalSocialNavigation-v0')
# env.reset()
# step = 0
# for _ in range(1000):
#     #env.render()
#     obs, _, terminated, truncated, *_ = env.step(env.action_space.sample())
#     step += 1
#     if terminated or truncated:
#         print(step)
#         break
# env.close()