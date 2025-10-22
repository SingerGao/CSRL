mpiexec -n 4 python main.py --cuda --env-name Hopper-v3 --num_steps 5000000 --reward_scale 1 --limit_kl --kl_target 5e-3 --update_interval 2 --seed 0 --hidden_dim 200

mpiexec -n 4 python main.py --cuda --env-name Humanoid-v3 --num_steps 1000000 --lr 1e-3  --reward_scale 10 --limit_kl --kl_target 5e-3 --update_interval 1 --seed 0

mpiexec -n 4 python main.py --cuda --env-name BipedalWalker-v3 --num_steps 5000000 --reward_scale 1 --limit_kl --kl_target 5e-3 --update_interval 2 --seed 0
