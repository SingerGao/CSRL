import argparse
import copy
import os
import pybullet_envs
import gym
import numpy as np
import itertools
import torch
import threading
import csv
import random
import time
from datetime import datetime
from env import make_pytorch_env
from ECAC import ECACAgent
from arguments import get_args
from torch.utils.tensorboard import SummaryWriter
from mpi4py import MPI

COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
MPI_SIZE =  COMM.Get_size()

def gather_bcast_transitions(transitions):
    list_transitions = COMM.gather(transitions, root=0)
    if RANK == 0:
        all_transitons = []
        for transitions in list_transitions:
            all_transitons.extend(transitions)
    else:
        all_transitons = None
    all_transitons = COMM.bcast(all_transitons, root=0)
    return all_transitons

def gather_bcast_data(recv_data):
    list_data = COMM.gather(recv_data, root=0)
    if RANK == 0:
        if isinstance(recv_data, list):# broadcasting transitions
            bcast_data = []
            for data in list_data:
                bcast_data.extend(data)
        else:
            bcast_data = list_data
    else:
        bcast_data = None
    bcast_data = COMM.bcast(bcast_data, root=0)
    return bcast_data

# CSO
class Particle():
    def __init__(self, size=1, p_max=6, p_min=-6, p_id=0):
        self.size = size
        self.position = np.array([p_min+np.random.uniform(0, 1)*(p_max-p_min) for i in range(size)])
        self.speed = np.zeros(size)
        self.fitness = None
        self.id = p_id
        self.p_max = p_max
        self.p_min = p_min
    
    def updateParticle(self, winner, best, center, phi):
        # update speed
        r1 = np.random.uniform(0, phi, self.size) 
        r2 = np.random.uniform(0, phi, self.size) 
        self.position = winner.position + r1*(center - winner.position) + r2*(best.position - winner.position)


def CSO_step(pop, best, phi):
    next_pop = [None]*len(pop)
    # calculate the center position
    center = np.array([part.position.tolist() for part in pop]).mean(axis=0)
    # generate pairs randomly
    r_list = np.random.permutation(len(pop)).tolist()
    r_pairs = list(zip(r_list[:int(len(pop)/2)],r_list[int(len(pop)/2):]))
    # do pairwise competitions
    for X1, X2 in r_pairs:
        if pop[X1].fitness >= pop[X2].fitness:
            winner = pop[X1]
            loser = pop[X2]
        else:
            winner = pop[X2]
            loser = pop[X1]
        next_pop[winner.id] = winner
        loser.updateParticle(winner, best, center, phi)
        next_pop[loser.id] = loser
    return next_pop


def run(args):
    algo_name = f'csrl'

    # Set GPU device.
    if args.cuda:
        torch.cuda.set_device(args.GPU_id)
        print('Program is running on GPU {}'.format(args.GPU_id))

    # Create environments.
    env = make_pytorch_env(args.env_name, clip_rewards=False)
    test_env = make_pytorch_env(
        args.env_name, episode_life=False, clip_rewards=False)

    # Set random seed.
    #SEED = (args.seed + RANK)*2
    SEED = args.seed
    env.seed(SEED)
    env.action_space.seed(SEED)
    test_env.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    # Set the number of max episode steps.
    try:
        max_episode_steps = env._max_episode_steps
    except:
        max_episode_steps = args.max_episode_steps

    # Specify directory for logging.
    name = args.env_name
    t = datetime.now().strftime("%m-%d_%H-%M-%S")
    log_dir = os.path.join(
        'logs', args.env_name, f'{t}_lr-{args.lr}_kl-{args.kl_target}_rs-{args.reward_scale}_limit-kl-{args.limit_kl}')

    # Create a ECAC agent.
    agent = ECACAgent(env, test_env, log_dir+f'_{RANK}', args.batch_size, args.lr, 
                     memory_size=args.memory_size, 
                     hidden_dim=args.hidden_dim, gamma=args.gamma, tau=args.tau, 
                     limit_kl=args.limit_kl, kl_target=args.kl_target/(RANK+1),
                     update_interval = args.update_interval, 
                     Q_updates_per_step=args.Q_updates_per_step, 
                     num_steps=args.num_steps, max_episode_steps=max_episode_steps, 
                     log_interval=args.log_interval, cuda=args.cuda)

    # Set directory for results and create tensorboard writers.
    if RANK == 0:
        return_log_dir = f'../results/{args.env_name}/{algo_name}'
        if not os.path.exists(return_log_dir):
            os.makedirs(return_log_dir)
        # csv file to record test returns.
        return_log_path = os.path.join(return_log_dir, f'{args.seed}.csv')
        with open(return_log_path, 'w') as csvfile:
            csv_writer = csv.writer(csvfile)
            csv_writer.writerow(['timepoint', 'return', 'algo'])

    # Create and initialize CSO population in process 0.
    if RANK == 0:
        policy_params = agent.policy.get_flat_params()
        pop_size = MPI_SIZE
        print(f'Population size: {pop_size}')
        nn_params_size = agent.policy.get_params_size()
        pop = [Particle(size=nn_params_size, p_max=args.chromos_range, p_min=-args.chromos_range, p_id=i) for i in range(pop_size)]
        best = pop[0]
        
        '''policy_params = [pop[i].position for i in range(len(pop))]
    else:
        policy_params = None
    policy_params = COMM.scatter(policy_params, root=0)
    agent.policy.set_params(policy_params)'''
    num_sample_episode = 2
    # Training Loop
    transitions = []
    reward2fitness = 0
    total_numsteps = 0 # Counting total actions steps.
    start_time = time.time()
    for i_episode in itertools.count(1):
        episode_reward = 0 # Total reward in one episode.
        episode_steps = 0 # Total steps in one episode.
        done = False # Episode end flag.
        state = env.reset() # Reset the env.
        while not done: # Run until episode ends.
            if args.start_steps > total_numsteps:
                action = env.action_space.sample()  # Sample action from uniform distibution.
            else:
                action = agent.explore(state)  # Sample action from policy.

            next_state, reward, done, _ = env.step(action) # Interact with env.
            episode_steps += 1
            episode_reward += reward

            # Ignore the "done" signal if it comes from hitting the time horizon.
            mask = 1 if episode_steps == max_episode_steps else float(not done) 
            # Append the transition to memory
            #scaled_reward = reward*(args.reward_scale+RANK*0.5)
            transitions.append((state, action, reward, next_state, mask))
            state = next_state
        reward2fitness += episode_reward
        if i_episode % num_sample_episode == 0:
            # Gathering and then broadcasting transitions when episode ends.
            transitions = gather_bcast_transitions(transitions)
            # CSO steps
            #if total_numsteps % args.cso_interval == 0:
            # 1. calculate the fitness values of all particles
            fitness = reward2fitness / num_sample_episode
            #fitness = episode_reward + 0.5*episode_steps # encourage more steps
            # 2. Gathering the fitness values and policy parameters
            fitness_values = COMM.gather(fitness, root=0)
            if RANK == 0:
                print('-' * 30 + f'Gen {i_episode}' + '-' * 30)
                print(f"fitness:")
                for i, fitness in enumerate(fitness_values):
                    pop[i].fitness = fitness
                    print(f'    {i}: {pop[i].fitness:<5.2f}')
                cur_best_id = np.argmax(fitness_values)
                print(f'best: {best.id}({best.fitness:<5.2f})-->{cur_best_id}({pop[cur_best_id].fitness:<5.2f})')
                best = pop[cur_best_id]
            policy_params = agent.policy.get_flat_params()
            policies_params = COMM.gather(policy_params, root=0)
            if RANK == 0:
                for i, policy_params in enumerate(policies_params):
                    pop[i].position = policy_params
                best = pop[cur_best_id]
            # 3. Generate new population
            if RANK == 0:
                pop = CSO_step(pop, best, args.phi)
                data = []
                for i, part in enumerate(pop):
                    data.append(part.position)
            else:
                data = None
            data = COMM.bcast(data, root=0)
            agent.policy.set_params(data[RANK])
            agent.backup_policy()

            # Reinforcement Learning steps
            for transition in transitions:
                agent.memory.push(*transition)
                total_numsteps += 1
                # Update all parameters of the networks.
                if len(agent.memory) > args.batch_size\
                       and total_numsteps % args.update_interval == 0\
                           and total_numsteps >= args.start_steps:
                    agent.update_parameters(args.reward_scale+RANK*2)

                # Testing.
                if RANK == 0 and total_numsteps % args.eval_interval == 0:
                    params_bak = agent.policy.get_flat_params()
                    agent.policy.set_params(best.position)
                    test_return = agent.evaluate()
                    agent.policy.set_params(params_bak)
                    print(f'==>Test|[{time.time()-start_time}] ' + f'Gen: {i_episode:<5}  '
                          f'Num steps: {total_numsteps:<5}  '
                          f'Test return: {test_return:<5.1f}  ')
                    with open(return_log_path, 'a') as csvfile:
                        csv_writer = csv.writer(csvfile)
                        csv_writer.writerow([total_numsteps/1000000.0, test_return, f'{algo_name}'])
            transitions = []
            reward2fitness = 0

        if total_numsteps > args.num_steps: # Break training loop.
            break

    env.close()
    test_env.close()
    

if __name__ == "__main__":
    args = get_args()
    run(args)
