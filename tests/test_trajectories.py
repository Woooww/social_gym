# from social_gym.envs.robotics.social_navigation import SocialNavigationEnv
# import matplotlib.pyplot as plt
# import numpy as np
# import torch
# import exputils as eu
# from pbl.agent import DiagGaussianActorCNN

# env = SocialNavigationEnv()
# obs_shape = {key:env.observation_space[key].shape for key in env.observation_space}
# actor = DiagGaussianActorCNN(obs_shape, env.action_space.shape)
# done = False
# observation, info = env.reset()
# while not done:
#     step = 0
#     action = actor(observation)
#     # action = action.sample()
#     observation, reward, terminated, truncated, info = env.step(action)
#     done = terminated or truncated
# env.render()
    

        

